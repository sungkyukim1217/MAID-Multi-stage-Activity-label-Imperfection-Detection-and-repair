import json
import os
import pandas as pd
import random
import torch
import time
import pm4py 
from collections import defaultdict, Counter
from openai import OpenAI
from threading import Thread
import re
import numpy as np

from collections import Counter, defaultdict
from pm4py.objects.log.util import dataframe_utils
from pm4py.algo.discovery.dfg import algorithm as dfg_algorithm
from pm4py.algo.discovery.heuristics import algorithm as heuristics_miner
from pm4py.objects.conversion.log import converter as log_converter
from pm4py.objects.conversion.process_tree import converter as pt_converter


def prepare_event_df(
    log_name: str,
    case_id: str = 'case_id',
    activity: str = 'activity',
    timestamp: str = 'timestamp',
    event_id: str = 'event_id',
    label: str = 'label',
    cols_map: dict | None = None,
    use_cols: list[str] | None = None
) -> pd.DataFrame:
    df = pd.read_csv(log_name)
    if cols_map is None:
        target_label_col = "Injection" if "Injection" in df.columns else "label"
        cols_map = {
            "Case": case_id,
            "Activity": activity,
            "Timestamp": timestamp,
            target_label_col: label,
        }
    if use_cols is None:
        use_cols = [event_id, case_id, activity, timestamp, label]
    df_new = df[list(cols_map.keys())].rename(columns=cols_map).copy()
    df_new.insert(0, event_id, pd.RangeIndex(len(df_new)))
    df_new[case_id] = pd.to_numeric(df_new[case_id], errors='coerce')
    df_new = df_new.sort_values(by=[case_id, event_id], ascending=[True, True])
    df_new[case_id] = df_new[case_id].astype(str)
    df_new[event_id] = df_new[event_id].astype(str)
    df_new = df_new[use_cols].copy()
    return df_new



def llm_call(
    model_version: str,
    api_key: str = None,
):
    SUPPORTED_OPENAI_MODELS = [
        "gpt-4.1-mini", "gpt-4o-mini", "gpt-4.1", "gpt-4o", "gpt-5", "gpt-5.1", "gpt-5.4-nano","gpt-5.4-mini"
    ]
    if model_version in SUPPORTED_OPENAI_MODELS:
        if api_key is None or not api_key.strip():
            raise ValueError(f"Error: API Key is missing for model '{model_version}'. Please provide a valid 'api_key'.")
        os.environ["OPENAI_API_KEY"] = api_key
        client = OpenAI()
        return client

        
    else:
        raise ValueError(f"Unsupported model_version: {model_version}")



def llm_gen(
    model_version: str,
    model_instance,
    prompt: list[dict],
    reasoning: bool = False,
    retries: int = 3
):
    SUPPORTED_OPENAI_MODELS = [
        "gpt-4.1-mini", "gpt-4o-mini", "gpt-4.1", "gpt-5.4-nano", "gpt-5.4-mini",
        "gpt-5", "gpt-5.1", "gpt-5.2", "gpt-5.3", "gpt-5.4"
    ]
    
    if model_version not in SUPPORTED_OPENAI_MODELS:
        raise ValueError(f"Unsupported model: {model_version}.")

    attempt = 0
    while attempt < retries:
        try:
            current_seed = int(random.randint(0, 1000000))
            
            # [수정 포인트] prompt 내부의 content에 혹시 모를 제어 문자가 있다면 정화
            # 가끔씩 발생하는 BadRequest 400 에러의 핵심 방어 로직입니다.
            safe_prompt = []
            for m in prompt:
                # 불필요한 제어 문자 제거 (\x00-\x1f 범위 등)
                clean_content = "".join(ch for ch in m['content'] if ord(ch) >= 32 or ch in "\n\r\t")
                safe_prompt.append({"role": m['role'], "content": clean_content})

            response = model_instance.chat.completions.create(
                model=model_version,
                messages=safe_prompt, # 정화된 프롬프트 사용
                temperature=0.0,
                seed=current_seed,
                response_format={"type": "json_object"},
            )
            
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty response received from LLM.")

            return json.loads(content)

        except Exception as e:
            attempt += 1
            # "We could not parse the JSON body" 문구가 포함된 경우 재시도 로직 진입
            error_msg = str(e)
            if "JSON body" in error_msg or "400" in error_msg or "rate_limit" in error_msg.lower():
                print(f"!!! [Attempt {attempt}/{retries}] Payload Parsing Error or Timeout: {error_msg[:100]}...")
                time.sleep(2)
                continue
            else:
                print(f"!!! [Critical Error] {e}")
                raise e

    raise Exception(f"Failed to receive a valid response after {retries} attempts.")



def parse_label(label_str):
    """'SYNONYMOUS(Bring drinks)' → ('SYNONYMOUS', 'Bring drinks'); NaN → (None, None)"""
    if pd.isna(label_str):
        return None, None
    m = re.match(r'([A-Z]+)\((.*)\)', str(label_str))
    if m:
        return m.group(1), m.group(2)
    return None, str(label_str)


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0
    return p, r, f


def run_evaluation(df, code_pattern, file_name, iteration, save_path):
    eval_df = df.copy()

    # ── label에서 (패턴, 원형 정답) 파싱 ──
    parsed = eval_df['label'].apply(parse_label)
    eval_df['_true_pattern'] = parsed.apply(lambda x: x[0])
    eval_df['_true_activity'] = parsed.apply(lambda x: x[1])

    true_act = eval_df['_true_activity']
    true_pat = eval_df['_true_pattern']
    restored = eval_df['restored_activity']

    has_true = true_act.notna()
    has_restored = restored.notna()
    pat_match = true_pat == code_pattern

    # ============================================================
    # ACCUMULATED — 패턴명 열을 업데이트하며 누적 평가
    # ============================================================
    if code_pattern not in eval_df.columns:
        eval_df[code_pattern] = np.nan
    eval_df.loc[has_restored, code_pattern] = eval_df.loc[has_restored, 'restored_activity']

    acc_col = eval_df[code_pattern]
    acc_has = acc_col.notna()

    # detection
    ad_tp = int((has_true & acc_has).sum())
    ad_fp = int((~has_true & acc_has).sum())
    ad_fn = int((has_true & ~acc_has).sum())
    ad_p, ad_r, ad_f = _prf(ad_tp, ad_fp, ad_fn)

    # fix(activity)
    af_tp = int((acc_has & (acc_col == true_act)).sum())
    af_fp = int((acc_has & (acc_col != true_act)).sum())
    af_fn = int((has_true & (acc_col != true_act)).sum())
    af_p, af_r, af_f = _prf(af_tp, af_fp, af_fn)

    # fix(패턴+activity)
    apf_tp = int((acc_has & (acc_col == true_act) & pat_match).sum())
    apf_fp = int((acc_has & ~((acc_col == true_act) & pat_match)).sum())
    apf_fn = int((pat_match & (acc_col != true_act)).sum())
    apf_p, apf_r, apf_f = _prf(apf_tp, apf_fp, apf_fn)

    # ============================================================
    # 출력
    # ============================================================
    print(f"\n===== EVAL [{code_pattern}] iter {iteration} =====")
    print(f"  detection      P/R/F1: {ad_p:.4f}/{ad_r:.4f}/{ad_f:.4f}  (TP/FP/FN={ad_tp}/{ad_fp}/{ad_fn})")
    print(f"  fix(activity)  P/R/F1: {af_p:.4f}/{af_r:.4f}/{af_f:.4f}  (TP/FP/FN={af_tp}/{af_fp}/{af_fn})")
    print(f"  fix(pat+act)   P/R/F1: {apf_p:.4f}/{apf_r:.4f}/{apf_f:.4f}  (TP/FP/FN={apf_tp}/{apf_fp}/{apf_fn})")
    print("=" * 50)

    results = {
        'target_log': file_name,
        'iteration': iteration,
        'accumulated': {
            'detection':             {'precision': ad_p,  'recall': ad_r,  'f1': ad_f},
            'fix_activity':          {'precision': af_p,  'recall': af_r,  'f1': af_f},
            'fix_pattern_activity':  {'precision': apf_p, 'recall': apf_r, 'f1': apf_f},
        },
    }

    if save_path is not None:
        fn_mask = has_true & (acc_col != true_act)
        fp_mask = (~has_true) & acc_has
        err = eval_df[fn_mask | fp_mask].copy()
        if not err.empty:
            err['error_type'] = np.where(err.index.isin(eval_df[fn_mask].index), 'FN', 'FP')
            out = err[['event_id', 'case_id', 'activity', code_pattern,
                       '_true_activity', '_true_pattern', 'label', 'error_type']].copy()
            out = out.rename(columns={
                'activity': 'current_activity',
                code_pattern: 'restored_value',
                '_true_activity': 'true_activity',
                '_true_pattern': 'true_pattern',
            })
            out.to_csv(save_path, index=False, encoding='utf-8-sig')
            print(f">>> Saved {len(out)} wrong rows (FN={fn_mask.sum()}, FP={fp_mask.sum()}) -> {save_path}")
        else:
            print(f">>> No wrong rows -> skipped ({save_path})")

    
    # ── activity 업데이트 ──
    mask = eval_df['restored_activity'].notna()
    eval_df.loc[mask, 'activity'] = eval_df.loc[mask, 'restored_activity']

    # ── 임시 열 삭제 ──
    drop_cols = ['_true_pattern', '_true_activity']
    if 'restored_activity' in eval_df.columns:
        drop_cols.append('restored_activity')
    eval_df = eval_df.drop(columns=drop_cols)

    return results, eval_df


def flatten_results(results):
    row = {'target_log': results['target_log'], 'iteration': results['iteration']}
    for metric in ['detection', 'fix_activity', 'fix_pattern_activity']:
        m = results['accumulated'][metric]
        row[f'accumulated_{metric}_precision'] = round(m['precision'], 4)
        row[f'accumulated_{metric}_recall']    = round(m['recall'],    4)
        row[f'accumulated_{metric}_f1']        = round(m['f1'],        4)
    return row

def save_results(all_rows, path='evaluation_results.csv'):
    """평탄화된 결과 행들(list of dict)을 CSV로 저장."""
    df = pd.DataFrame(all_rows)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f">>> Saved {len(df)} rows to {path}")
    return df



def save_errors(df, pattern, save_path):
    """이번 iteration의 누적 기준 틀린 행(FN+FP) 전체를 CSV로 저장. 틀린 게 없으면 저장 안 함."""
    def parse_label(label):
        if pd.isna(label):
            return None, None
        m = re.match(r'([A-Z]+)\((.*)\)', str(label))
        return (m.group(1), m.group(2)) if m else (None, str(label))

    tmp = df.copy()
    parsed = tmp['label'].apply(parse_label)
    tmp['true_activity'] = parsed.apply(lambda x: x[1])
    tmp['true_pattern'] = parsed.apply(lambda x: x[0])

    acc = tmp[pattern]
    has_true = tmp['true_activity'].notna()

    fn_mask = has_true & (acc != tmp['true_activity'])
    fp_mask = (~has_true) & acc.notna()

    err = tmp[fn_mask | fp_mask].copy()

    # 틀린 게 없으면 저장하지 않고 넘어감
    if err.empty:
        print(f">>> No wrong rows -> skipped saving ({save_path})")
        return False

    err['error_type'] = np.where(err.index.isin(tmp[fn_mask].index), 'FN', 'FP')
    out = err[['event_id', 'case_id', 'activity', pattern, 'true_activity', 'true_pattern', 'label', 'error_type']].copy()
    out = out.rename(columns={
        'activity': 'current_activity',
        pattern: 'restored_value',
    })
    out.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f">>> Saved {len(out)} wrong rows (FN={fn_mask.sum()}, FP={fp_mask.sum()}) -> {save_path}")
    return True