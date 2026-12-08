"""load_events.py — per-session word_on event extraction.

For each session row, build the word_on event table (WORD + PRE_WORD copies)
under <root_dir>/word_on/events/: the session's BIDS events.tsv in the CML
schema (type / mstime / eegoffset / trial), each word flagged as later recalled.
Called from prepare_sessions.run_get_events_worker per session, then aggregated
by prepare_sessions.stage_build_final_df.
"""
# pyright: reportUnknownMemberType=warning, reportUnknownArgumentType=warning, reportUnknownVariableType=warning, reportAttributeAccessIssue=warning
from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
from os.path import join, exists as ex

import pandas as pd

from misc import get_dfrow, ftag
from project_paths import SCRATCH_DIR as _SCRATCH_DIR
import helper
from helper import get_sr

root_dir: str = str(_SCRATCH_DIR)

NDArrayAny = npt.NDArray[Any]

# lists dropped from single sessions
BAD_LIST_QUERY = {('R1329T', 'FR1', 0): 'trial != 4',
                  ('R1341T', 'FR1', 1): 'trial != 8',
                  ('R1374T', 'FR1', 0): 'trial != 1',
                  ('R1488T', 'catFR1', 0): 'trial != 11',
                  ('TJ040', 'pyFR', 0): 'trial != 6',
                  ('FR060', 'pyFR', 1): 'trial != 1'}


def bids_events(dfrow: Any) -> pd.DataFrame:
    """The session's BIDS events in the CML schema: `type` (trial_type), `mstime` (onset, ms),
    `eegoffset` (sample), `trial` (list), minus BAD_LIST_QUERY's list."""
    sub, exp, sess = dfrow
    events = helper.bids_reader(dfrow, eeg=False).load_events()
    events = events.rename(columns={'trial_type': 'type', 'sample': 'eegoffset', 'list': 'trial'})
    events['mstime'] = (events['onset'] * 1000).round().astype(int)
    events['subject'], events['session'], events['experiment'] = sub, sess, exp
    events = events.sort_values(by=['mstime', 'eegoffset'], kind='stable').reset_index(drop=True)
    key = (sub, exp, int(sess))
    return events.query(BAD_LIST_QUERY[key]) if key in BAD_LIST_QUERY else events


def correct_recall(events: pd.DataFrame) -> pd.Series | dict:
    """mstime -> whether that study word (lists 1..n) was recalled in its list; {} if the session has no recalls."""
    if len(events.query('type == "REC_WORD"')) == 0:
        return {}
    n_lists = np.max(events['trial'])
    item_col_name = 'item_name' if 'item_name' in events.columns else 'item'
    study_events = events.query(f'(type=="WORD") & (0<trial<={n_lists})').reset_index(drop=True)
    if study_events.duplicated(['trial', 'serialpos']).any():   # malformed lists (R1171M FR1 2): session excluded
        raise ValueError('duplicate (list, serial position) study words')
    rec_events = events.query(f'(type==["REC_WORD", "REC_WORD_VV"]) & (0<trial<={n_lists})')
    assert np.all(np.asarray([type(item) == str for item in events.query('type == "REC_WORD_VV"')[item_col_name].values]))
    rec_events = rec_events[np.asarray([type(item) == str for item in rec_events[item_col_name].values])]
    recalled = study_events.apply(lambda r: bool(np.isin(r[item_col_name],
                                  rec_events[rec_events['trial'] == r['trial']][item_col_name])), axis=1)
    return pd.Series(recalled.to_numpy(), index=study_events['mstime'])


def fix_event_cols(events: pd.DataFrame) -> pd.DataFrame:
    """Drop irrelevant cols + coerce a few to int, so the events-JSON schema is
    stable across data sources."""
    for col in ['answer', 'test', 'response_time']:
        if col in events.columns:
            events = events.drop(col, axis=1)
    for col in ['session', 'trial', 'eegoffset', 'mstime']:
        if col in events.columns:
            events[col] = events[col].astype(int)
    return events


def add_pre_events(post_evs: pd.DataFrame, pre_type: str) -> tuple[pd.DataFrame, NDArrayAny]:
    """Append PRE-window copies of the post events for a pre/post physiological
    contrast. The copies share the post events' onsets but are relabeled
    (type=pre_type, e.g. PRE_WORD); the separate-load contrast pathway epochs
    them at the pre window. Returns (combined, mask) with mask True for the POST
    (original) events and False for the PRE copies.
    """
    pre_evs = post_evs.copy()
    pre_evs['type'] = pre_type
    combined = pd.concat([post_evs, pre_evs], ignore_index=True)
    mask = np.concatenate([np.ones(len(post_evs), dtype=bool),
                           np.zeros(len(pre_evs), dtype=bool)])
    return combined, mask


def get_events(dfrow: pd.Series | list[Any] | NDArrayAny) -> None:
    """Write `<root_dir>/word_on/events/<ftag>_events.json` (+ metadata) for one
    session: WORD events and their PRE_WORD copies (mask True = WORD)."""
    helper.root_dir = root_dir
    dfrow = get_dfrow(cast("list[Any]", list(dfrow)) if isinstance(dfrow, pd.Series) else dfrow)
    sr = get_sr(dfrow)
    events = bids_events(dfrow)
    # first word of each list follows the countdown, not a blank screen
    word_evs = events.query('type == "WORD"').query('serialpos > 1').copy()
    # later recalled; NaN if the session has no recalls
    word_evs['correct_recall'] = word_evs['mstime'].map(correct_recall(events)).astype(float)
    word_evs, mask = add_pre_events(fix_event_cols(word_evs), 'PRE_WORD')
    pd.Series({'sr': sr, 'mask': mask}).to_json(join(root_dir, 'word_on', 'events', f'{ftag(dfrow)}_events_metadata.json'))
    word_evs.to_json(join(root_dir, 'word_on', 'events', f'{ftag(dfrow)}_events.json'))


def check_events(dfrow: pd.Series, beh: str) -> bool:
    """True if the events JSON for this session/behavior exists on disk."""
    name_tuple = cast("tuple[Any, ...]", dfrow.name)
    dfrow = get_dfrow(list(name_tuple))
    fname = join(root_dir, beh, 'events', f'{ftag(dfrow)}_events.json')
    return ex(fname)
