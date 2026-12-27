//! Reference picture list construction (spec clauses 8.2.4.1 to 8.2.4.3)
//! for frames and field pictures: initial ordering by picture number or
//! picture order count, field parity interleaving (8.2.4.2.5) and the
//! modification syntax of Table 7-7.

use rpv_core::{Error, Result};
use rpv_h264::syntax::{Slice, Sps};

fn invalid(s: &str) -> Error {
    Error::Invalid(format!("H.264 ref lists: {s}"))
}

/// Parity of a reference picture list entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    Frame = 0,
    Top = 1,
    Bottom = 2,
}

impl Parity {
    pub fn from_bottom(bottom: bool) -> Self {
        if bottom { Self::Bottom } else { Self::Top }
    }

    pub fn is_bottom(self) -> bool {
        matches!(self, Self::Bottom)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_field(self) -> bool {
        !matches!(self, Self::Frame)
    }
}

/// An entry of a constructed reference list: metadata index plus parity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefEntry {
    pub meta_idx: u32,
    pub parity: Parity,
}

/// One reference picture of the current picture as the parser reports it.
/// `frame_num` is the raw `frame_num`. `field_long` and `field_ref` hold
/// `[top, bottom]` long-term indices and reference flags (equal for frames).
#[derive(Clone, Copy, Debug)]
pub struct RefMeta {
    pub slot: u8,
    pub frame_num: u16,
    pub field_long: [Option<u32>; 2],
    pub field_ref: [bool; 2],
    pub poc: [i32; 2],
    pub missing: bool,
}

impl RefMeta {
    pub(crate) fn is_long(self, parity: Parity) -> Option<u32> {
        match parity {
            Parity::Top => self.field_long[0],
            Parity::Bottom => self.field_long[1],
            Parity::Frame => match (self.field_long[0], self.field_long[1]) {
                (Some(a), Some(b)) if a == b => Some(a),
                _ => None,
            },
        }
    }

    fn is_short(self, parity: Parity) -> bool {
        match parity {
            Parity::Top => self.field_ref[0] && self.field_long[0].is_none(),
            Parity::Bottom => self.field_ref[1] && self.field_long[1].is_none(),
            Parity::Frame => {
                (self.field_ref[0] && self.field_long[0].is_none())
                    && (self.field_ref[1] && self.field_long[1].is_none())
            }
        }
    }

    fn frame_sort_poc(self) -> i32 {
        match (self.field_ref[0], self.field_ref[1]) {
            (true, true) => self.poc[0].min(self.poc[1]),
            (true, false) => self.poc[0],
            (false, true) => self.poc[1],
            (false, false) => self.poc[0].min(self.poc[1]),
        }
    }

    fn short_sort_poc(self) -> i32 {
        match (self.is_short(Parity::Top), self.is_short(Parity::Bottom)) {
            (true, true) => self.poc[0].min(self.poc[1]),
            (true, false) => self.poc[0],
            (false, true) => self.poc[1],
            (false, false) => self.poc[0].min(self.poc[1]),
        }
    }

    fn min_short_frame_num_ok(self) -> bool {
        self.is_short(Parity::Top) || self.is_short(Parity::Bottom)
    }

    fn min_long_idx(self) -> Option<u32> {
        match (self.field_long[0], self.field_long[1]) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

/// An entry of a constructed reference list, or `None` for "no reference picture".
pub type Entry = Option<RefEntry>;

/// `FrameNumWrap` of a short-term reference (equation 8-27).
fn frame_num_wrap(frame_num: u16, curr_frame_num: u16, max_frame_num: u32) -> i32 {
    if frame_num > curr_frame_num {
        frame_num as i32 - max_frame_num as i32
    } else {
        frame_num as i32
    }
}

/// `PicNum` of a short-term entry (equations 8-28 and 8-29).
fn pic_num_entry(
    meta: &RefMeta,
    parity: Parity,
    curr_frame_num: u16,
    max_frame_num: u32,
    curr_field: Option<bool>,
) -> i32 {
    let wrap = frame_num_wrap(meta.frame_num, curr_frame_num, max_frame_num);
    match curr_field {
        None => wrap,
        Some(curr_bottom) => 2 * wrap + i32::from(parity.is_bottom() == curr_bottom),
    }
}

/// `LongTermPicNum` of a long-term entry (equations 8-28 and 8-30).
fn long_term_pic_num_entry(
    meta: &RefMeta,
    parity: Parity,
    curr_field: Option<bool>,
) -> Option<i32> {
    let lt = meta.is_long(parity)? as i32;
    Some(match curr_field {
        None => lt,
        Some(curr_bottom) => 2 * lt + i32::from(parity.is_bottom() == curr_bottom),
    })
}

/// Interleaves same-parity and opposite-parity fields starting with the
/// same parity (clause 8.2.4.2.5).
fn interleave_fields(same: Vec<RefEntry>, opp: Vec<RefEntry>) -> Vec<RefEntry> {
    let mut out = Vec::with_capacity(same.len() + opp.len());
    let mut si = same.into_iter();
    let mut oi = opp.into_iter();
    loop {
        match (si.next(), oi.next()) {
            (Some(s), Some(o)) => {
                out.push(s);
                out.push(o);
            }
            (Some(s), None) => {
                out.push(s);
                out.extend(si);
                break;
            }
            (None, Some(o)) => {
                out.push(o);
                out.extend(oi);
                break;
            }
            (None, None) => break,
        }
    }
    out
}

/// Expands ordered reference frames into interleaved same/opposite parity
/// field entries (clause 8.2.4.2.5).
fn expand_fields<F>(
    ordered_frames: &[u32],
    refs: &[RefMeta],
    curr_bottom: bool,
    keep: F,
) -> Vec<RefEntry>
where
    F: Fn(&RefMeta, usize) -> bool,
{
    let same_idx = usize::from(curr_bottom);
    let opp_idx = usize::from(!curr_bottom);
    let same_parity = Parity::from_bottom(curr_bottom);
    let opp_parity = Parity::from_bottom(!curr_bottom);
    let mut same = Vec::new();
    let mut opp = Vec::new();
    for &i in ordered_frames {
        let r = &refs[i as usize];
        if keep(r, same_idx) {
            same.push(RefEntry {
                meta_idx: i,
                parity: same_parity,
            });
        }
        if keep(r, opp_idx) {
            opp.push(RefEntry {
                meta_idx: i,
                parity: opp_parity,
            });
        }
    }
    interleave_fields(same, opp)
}

/// Initial RefPicList0 for P slices in frames (clause 8.2.4.2.1): short-term
/// references by descending PicNum, then long-term by ascending index.
fn initial_p_frame(refs: &[RefMeta], curr_frame_num: u16, max_frame_num: u32) -> Vec<Entry> {
    let mut short: Vec<u32> = refs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_short(Parity::Frame))
        .map(|(i, _)| i as u32)
        .collect();
    short.sort_by_key(|&i| {
        std::cmp::Reverse(frame_num_wrap(
            refs[i as usize].frame_num,
            curr_frame_num,
            max_frame_num,
        ))
    });
    let mut long: Vec<u32> = refs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_long(Parity::Frame).is_some())
        .map(|(i, _)| i as u32)
        .collect();
    long.sort_by_key(|&i| refs[i as usize].min_long_idx());
    short
        .into_iter()
        .chain(long)
        .map(|meta_idx| {
            Some(RefEntry {
                meta_idx,
                parity: Parity::Frame,
            })
        })
        .collect()
}

/// Initial RefPicList0 for P slices in fields (clauses 8.2.4.2.2 and 8.2.4.2.5).
fn initial_p_field(
    refs: &[RefMeta],
    curr_frame_num: u16,
    max_frame_num: u32,
    curr_bottom: bool,
) -> Vec<Entry> {
    let mut short_frames: Vec<u32> = refs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.min_short_frame_num_ok())
        .map(|(i, _)| i as u32)
        .collect();
    short_frames.sort_by_key(|&i| {
        std::cmp::Reverse(frame_num_wrap(
            refs[i as usize].frame_num,
            curr_frame_num,
            max_frame_num,
        ))
    });
    let mut long_frames: Vec<u32> = refs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.min_long_idx().is_some())
        .map(|(i, _)| i as u32)
        .collect();
    long_frames.sort_by_key(|&i| refs[i as usize].min_long_idx());
    let mut out = expand_fields(&short_frames, refs, curr_bottom, |r, f| {
        r.field_ref[f] && r.field_long[f].is_none()
    });
    out.extend(expand_fields(&long_frames, refs, curr_bottom, |r, f| {
        r.field_long[f].is_some()
    }));
    out.into_iter().map(Some).collect()
}

/// Initial RefPicList0 and RefPicList1 for B slices in frames
/// (clause 8.2.4.2.3).
fn initial_b_frame(refs: &[RefMeta], curr_poc: i32, poc_type: u32, list: usize) -> Vec<Entry> {
    let usable = |i: usize| !(poc_type == 0 && refs[i].missing);
    let mut past: Vec<u32> = Vec::new();
    let mut future: Vec<u32> = Vec::new();
    for (i, r) in refs.iter().enumerate() {
        if r.is_short(Parity::Frame) && usable(i) {
            if r.frame_sort_poc() < curr_poc {
                past.push(i as u32);
            } else {
                future.push(i as u32);
            }
        }
    }
    past.sort_by_key(|&i| std::cmp::Reverse(refs[i as usize].frame_sort_poc()));
    future.sort_by_key(|&i| refs[i as usize].frame_sort_poc());
    let mut out = if list == 0 {
        past.into_iter().chain(future).collect::<Vec<u32>>()
    } else {
        future.into_iter().chain(past).collect::<Vec<u32>>()
    };
    let mut long: Vec<u32> = refs
        .iter()
        .enumerate()
        .filter(|(i, r)| r.is_long(Parity::Frame).is_some() && usable(*i))
        .map(|(i, _)| i as u32)
        .collect();
    long.sort_by_key(|&i| refs[i as usize].min_long_idx());
    out.extend(long);
    out.into_iter()
        .map(|meta_idx| {
            Some(RefEntry {
                meta_idx,
                parity: Parity::Frame,
            })
        })
        .collect()
}

/// Initial RefPicList0 and RefPicList1 for B slices in fields
/// (clauses 8.2.4.2.4 and 8.2.4.2.5). Note `<= curr_poc` for past references.
fn initial_b_field(
    refs: &[RefMeta],
    curr_poc: i32,
    poc_type: u32,
    list: usize,
    curr_bottom: bool,
) -> Vec<Entry> {
    let usable = |i: usize| !(poc_type == 0 && refs[i].missing);
    let mut past: Vec<u32> = Vec::new();
    let mut future: Vec<u32> = Vec::new();
    for (i, r) in refs.iter().enumerate() {
        if r.min_short_frame_num_ok() && usable(i) {
            if r.short_sort_poc() <= curr_poc {
                past.push(i as u32);
            } else {
                future.push(i as u32);
            }
        }
    }
    past.sort_by_key(|&i| std::cmp::Reverse(refs[i as usize].short_sort_poc()));
    future.sort_by_key(|&i| refs[i as usize].short_sort_poc());
    let short_frames: Vec<u32> = if list == 0 {
        past.into_iter().chain(future).collect()
    } else {
        future.into_iter().chain(past).collect()
    };
    let mut long_frames: Vec<u32> = refs
        .iter()
        .enumerate()
        .filter(|(i, r)| r.min_long_idx().is_some() && usable(*i))
        .map(|(i, _)| i as u32)
        .collect();
    long_frames.sort_by_key(|&i| refs[i as usize].min_long_idx());
    let mut out = expand_fields(&short_frames, refs, curr_bottom, |r, f| {
        r.field_ref[f] && r.field_long[f].is_none()
    });
    out.extend(expand_fields(&long_frames, refs, curr_bottom, |r, f| {
        r.field_long[f].is_some()
    }));
    out.into_iter().map(Some).collect()
}

/// Applies one slice's reference list modification instructions
/// (clauses 8.2.4.3.1 and 8.2.4.3.2) to an initial list of `size` entries.
fn modify(
    list: &mut Vec<Entry>,
    refs: &[RefMeta],
    instructions: &[(u32, u32)],
    size: usize,
    curr_frame_num: u16,
    max_frame_num: u32,
    curr_field: Option<bool>,
) {
    let (max_pic_num, curr_pic_num) = match curr_field {
        None => (max_frame_num as i32, curr_frame_num as i32),
        Some(_) => (2 * max_frame_num as i32, 2 * curr_frame_num as i32 + 1),
    };
    let candidates: &[Parity] = match curr_field {
        None => &[Parity::Frame],
        Some(b) => {
            if b {
                &[Parity::Bottom, Parity::Top]
            } else {
                &[Parity::Top, Parity::Bottom]
            }
        }
    };
    let mut pic_num_pred = curr_pic_num;
    list.resize(size + 1, None);
    for (ref_idx, &(op, arg)) in instructions.iter().enumerate() {
        if ref_idx > size {
            return;
        }
        let (target, moved_key) = match op {
            0 | 1 => {
                let diff = arg as i32 + 1;
                let unwrapped = if op == 0 {
                    pic_num_pred - diff
                } else {
                    pic_num_pred + diff
                };
                let no_wrap = if unwrapped < 0 {
                    unwrapped + max_pic_num
                } else if unwrapped >= max_pic_num {
                    unwrapped - max_pic_num
                } else {
                    unwrapped
                };
                pic_num_pred = no_wrap;
                let pic_num_lx = if no_wrap > curr_pic_num {
                    no_wrap - max_pic_num
                } else {
                    no_wrap
                };
                let mut found = None;
                'search: for (i, r) in refs.iter().enumerate() {
                    for &p in candidates {
                        if r.is_short(p)
                            && pic_num_entry(r, p, curr_frame_num, max_frame_num, curr_field)
                                == pic_num_lx
                        {
                            found = Some(RefEntry {
                                meta_idx: i as u32,
                                parity: p,
                            });
                            break 'search;
                        }
                    }
                }
                (found, pic_num_lx)
            }
            _ => {
                let mut found = None;
                'search_lt: for (i, r) in refs.iter().enumerate() {
                    for &p in candidates {
                        if long_term_pic_num_entry(r, p, curr_field) == Some(arg as i32) {
                            found = Some(RefEntry {
                                meta_idx: i as u32,
                                parity: p,
                            });
                            break 'search_lt;
                        }
                    }
                }
                (found, arg as i32)
            }
        };
        for c_idx in (ref_idx + 1..list.len()).rev() {
            list[c_idx] = list[c_idx - 1];
        }
        list[ref_idx] = target;
        let ref_idx = ref_idx + 1;
        let mut n_idx = ref_idx;
        for c_idx in ref_idx..list.len() {
            let duplicate = list[c_idx].is_some_and(|e| {
                let r = &refs[e.meta_idx as usize];
                if op == 2 {
                    long_term_pic_num_entry(r, e.parity, curr_field) == Some(moved_key)
                } else {
                    r.is_short(e.parity)
                        && pic_num_entry(r, e.parity, curr_frame_num, max_frame_num, curr_field)
                            == moved_key
                }
            });
            if !duplicate {
                list[n_idx] = list[c_idx];
                n_idx += 1;
            }
        }
    }
    list.truncate(size);
}

/// Builds the reference picture lists of one slice (clause 8.2.4).
pub fn build_lists(
    sps: &Sps,
    slice: &Slice,
    refs: &[RefMeta],
    curr_poc: i32,
) -> Result<(Vec<Entry>, Vec<Entry>)> {
    if refs.is_empty() {
        return Err(invalid("no reference picture for an inter slice"));
    }
    let max_frame_num = 1u32 << sps.log2_frame_num;
    let curr_field = slice.field.then_some(slice.bottom);
    let size0 = slice.active_refs[0] as usize;
    let mut list0 = if slice.kind == 1 {
        if let Some(bottom) = curr_field {
            initial_b_field(refs, curr_poc, sps.poc_type, 0, bottom)
        } else {
            initial_b_frame(refs, curr_poc, sps.poc_type, 0)
        }
    } else if let Some(bottom) = curr_field {
        initial_p_field(refs, slice.frame_num, max_frame_num, bottom)
    } else {
        initial_p_frame(refs, slice.frame_num, max_frame_num)
    };
    let mut list1 = Vec::new();
    if slice.kind == 1 {
        list1 = if let Some(bottom) = curr_field {
            initial_b_field(refs, curr_poc, sps.poc_type, 1, bottom)
        } else {
            initial_b_frame(refs, curr_poc, sps.poc_type, 1)
        };
        if list0.len() == list1.len() && list1.len() > 1 && list0 == list1 {
            list1.swap(0, 1);
        }
    }
    let default0 = list0.first().copied().flatten();
    if !slice.modifications[0].is_empty() || list0.len() != size0 {
        modify(
            &mut list0,
            refs,
            &slice.modifications[0],
            size0,
            slice.frame_num,
            max_frame_num,
            curr_field,
        );
    }
    let default = default0.unwrap_or(RefEntry {
        meta_idx: 0,
        parity: curr_field.map_or(Parity::Frame, Parity::from_bottom),
    });
    for entry in &mut list0 {
        if entry.is_none() {
            *entry = Some(default);
        }
    }
    if slice.kind == 1 {
        let size1 = slice.active_refs[1] as usize;
        let default1 = list1.first().copied().flatten().unwrap_or(default);
        if !slice.modifications[1].is_empty() || list1.len() != size1 {
            modify(
                &mut list1,
                refs,
                &slice.modifications[1],
                size1,
                slice.frame_num,
                max_frame_num,
                curr_field,
            );
        }
        for entry in &mut list1 {
            if entry.is_none() {
                *entry = Some(default1);
            }
        }
    }
    Ok((list0, list1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sps() -> Sps {
        let mut s = rpv_h264::syntax::parse_sps(&[
            0x67, 0x42, 0xc0, 0x0c, 0xda, 0x05, 0x06, 0x7e, 0x7c, 0x04, 0x40, 0, 0, 0xfa, 0x40, 0,
            0x2e, 0xe0, 0x03, 0xc5, 0x0a, 0xa8,
        ])
        .unwrap();
        s.poc_type = 2;
        s.log2_frame_num = 4;
        s
    }

    fn slice(kind: u32) -> Slice {
        Slice {
            first_mb: 0,
            kind,
            pps_id: 0,
            frame_num: 0,
            field: false,
            bottom: false,
            idr: false,
            idr_id: 0,
            reference: true,
            poc_lsb: 0,
            delta_bottom: 0,
            delta: [0; 2],
            no_prior_output: false,
            long_term: false,
            adaptive: false,
            mmco: Vec::new(),
            modifications: [Vec::new(), Vec::new()],
            active_refs: [1; 2],
            direct_spatial: false,
            init_idc: 0,
            weights: None,
            qp_delta: 0,
            disable_deblock: 0,
            alpha_offset: 0,
            beta_offset: 0,
            header_bits: 0,
        }
    }

    fn refs(spec: &[(u16, i32, Option<u32>)]) -> Vec<RefMeta> {
        spec.iter()
            .map(|&(frame_num, poc, long)| RefMeta {
                slot: frame_num as u8,
                frame_num,
                field_long: [long; 2],
                field_ref: [true; 2],
                poc: [poc; 2],
                missing: false,
            })
            .collect()
    }

    fn frame_nums(list: &[Entry], meta: &[RefMeta]) -> Vec<u16> {
        list.iter()
            .map(|e| meta[e.unwrap().meta_idx as usize].frame_num)
            .collect()
    }

    #[test]
    fn p_lists_order_short_term_by_descending_pic_num_then_long_term() {
        // The example of clause 8.2.4.2.1: PicNum 303, 302, 300 with
        // long-term indices 0 and 3.
        let meta = refs(&[
            (300, 0, None),
            (303, 0, None),
            (302, 0, None),
            (1, 0, Some(3)),
            (2, 0, Some(0)),
        ]);
        let mut s = slice(0);
        s.frame_num = 303;
        s.active_refs = [5; 2];
        let (list0, _) = build_lists(&sps(), &s, &meta, 0).unwrap();
        assert_eq!(frame_nums(&list0, &meta), vec![303, 302, 300, 2, 1]);
        let longs: Vec<u32> = list0[3..]
            .iter()
            .map(|e| meta[e.unwrap().meta_idx as usize].field_long[0].unwrap())
            .collect();
        assert_eq!(longs, [0, 3]);
    }

    #[test]
    fn p_lists_wrap_frame_num_around_max() {
        // MaxFrameNum 16: the current frame_num 0 comes right after a wrap,
        // so frame_num 15 is the most recent reference (equation 8-27 wraps
        // it to -1), 14 the next, and 2/1 are the oldest (pre-wrap).
        let meta = refs(&[(2, 0, None), (15, 0, None), (1, 0, None), (14, 0, None)]);
        let mut s = slice(0);
        s.frame_num = 0;
        s.active_refs = [4; 2];
        let (list0, _) = build_lists(&sps(), &s, &meta, 0).unwrap();
        assert_eq!(frame_nums(&list0, &meta), vec![15, 14, 2, 1]);
    }

    #[test]
    fn b_lists_split_by_poc_around_the_current_picture() {
        let meta = refs(&[
            (3, 6, None),
            (2, 4, None),
            (1, -4, None),
            (0, -2, None),
            (5, 8, None),
        ]);
        let mut s = slice(1);
        s.active_refs = [5; 2];
        let (list0, list1) = build_lists(&sps(), &s, &meta, 0).unwrap();
        let pocs = |l: &[Entry]| -> Vec<i32> {
            l.iter()
                .map(|e| meta[e.unwrap().meta_idx as usize].poc[0])
                .collect()
        };
        // List 0: past descending, then future ascending. List 1: future
        // ascending, then past descending.
        assert_eq!(pocs(&list0), vec![-2, -4, 4, 6, 8]);
        assert_eq!(pocs(&list1), vec![4, 6, 8, -2, -4]);
    }

    #[test]
    fn identical_b_lists_swap_their_first_two_entries() {
        // Both lists contain only past references, so list 0 is the reverse
        // of list 1 without the switch; with it, the first two swap.
        let meta = refs(&[(0, -2, None), (1, -4, None)]);
        let mut s = slice(1);
        s.active_refs = [2; 2];
        let (list0, list1) = build_lists(&sps(), &s, &meta, 0).unwrap();
        assert_eq!(list0[0], list1[1]);
        assert_eq!(list0[1], list1[0]);
        assert_eq!(list0, list1.iter().copied().rev().collect::<Vec<_>>());
    }

    #[test]
    fn identical_b_lists_switch_before_the_active_count_truncates() {
        // The oracle switches the first two list 1 entries on the full
        // initial lists, so it happens even when only one reference is
        // active (HCMP1_HHI_A's final B frame: L1[0] is the second
        // past picture, not the first).
        let meta = refs(&[(0, -2, None), (1, -4, None)]);
        let mut s = slice(1);
        s.active_refs = [1; 2];
        let (list0, list1) = build_lists(&sps(), &s, &meta, 0).unwrap();
        assert_eq!(frame_nums(&list0, &meta), vec![0]);
        assert_eq!(frame_nums(&list1, &meta), vec![1]);
    }

    #[test]
    fn identical_b_lists_switch_happens_before_modification() {
        // A modification of list 1 places its own picture at index 0 after
        // the switch, restoring the initial order (POC 496 of HCMP1_HHI_A:
        // the switch alone would leave picture 1 first, the modification
        // moves picture 0 back). Switching after the modification would see
        // the lists identical again and swap them wrongly.
        let meta = refs(&[(0, -2, None), (1, -4, None), (2, -6, None)]);
        let mut s = slice(1);
        s.active_refs = [2; 2];
        // modification_of_pic_nums_idc 0 (subtract) with 15: CurrPicNum 0
        // minus 16 wraps to 0, moving picture 0 to index 0 of list 1.
        s.modifications[1] = vec![(0, 15)];
        let (list0, list1) = build_lists(&sps(), &s, &meta, 0).unwrap();
        assert_eq!(frame_nums(&list0, &meta), vec![0, 1]);
        assert_eq!(frame_nums(&list1, &meta), vec![0, 1]);
    }

    #[test]
    fn modification_moves_a_picture_to_the_front_and_drops_duplicates() {
        let meta = refs(&[(0, 0, None), (1, 0, None), (2, 0, None)]);
        let mut s = slice(0);
        s.frame_num = 2;
        s.active_refs = [3; 2];
        // modification_of_pic_nums_idc 0 with abs_diff_pic_num_minus1 1:
        // move the picture with CurrPicNum - 2 = 0 to index 0.
        s.modifications[0] = vec![(0, 1)];
        let (list0, _) = build_lists(&sps(), &s, &meta, 0).unwrap();
        assert_eq!(frame_nums(&list0, &meta), vec![0, 2, 1]);
    }

    #[test]
    fn b_lists_skip_non_existing_pictures_with_poc_type_zero() {
        let mut meta = refs(&[(0, -4, None), (1, -2, None)]);
        meta[1].missing = true;
        let mut s = slice(1);
        s.active_refs = [1; 2];
        let sps = {
            let mut s = sps();
            s.poc_type = 0;
            s
        };
        let (list0, _) = build_lists(&sps, &s, &meta, 0).unwrap();
        assert_eq!(frame_nums(&list0, &meta), vec![0]);
    }

    #[test]
    fn b_field_lists_include_equal_poc_in_past_and_interleave_parity() {
        let meta = vec![
            RefMeta {
                slot: 0,
                frame_num: 1,
                field_long: [None; 2],
                field_ref: [true; 2],
                poc: [4, 5],
                missing: false,
            },
            RefMeta {
                slot: 1,
                frame_num: 2,
                field_long: [None; 2],
                field_ref: [true; 2],
                poc: [6, 7],
                missing: false,
            },
        ];
        let mut s = slice(1);
        s.field = true;
        s.bottom = true;
        s.active_refs = [4; 2];
        // curr_poc = 4 equals frame 0's POC (4), so frame 0 goes in past (<= curr_poc)
        // and frame 1 (6) in future. Current is bottom, so same parity is Bottom first.
        let (list0, list1) = build_lists(&sps(), &s, &meta, 4).unwrap();
        let summary = |l: &[Entry]| -> Vec<(u16, Parity)> {
            l.iter()
                .map(|e| {
                    let e = e.unwrap();
                    (meta[e.meta_idx as usize].frame_num, e.parity)
                })
                .collect()
        };
        assert_eq!(
            summary(&list0),
            vec![
                (1, Parity::Bottom),
                (1, Parity::Top),
                (2, Parity::Bottom),
                (2, Parity::Top),
            ]
        );
        assert_eq!(
            summary(&list1),
            vec![
                (2, Parity::Bottom),
                (2, Parity::Top),
                (1, Parity::Bottom),
                (1, Parity::Top),
            ]
        );
    }

    #[test]
    fn field_modification_selects_by_field_pic_num_and_parity() {
        let meta = vec![
            RefMeta {
                slot: 0,
                frame_num: 1,
                field_long: [None; 2],
                field_ref: [true; 2],
                poc: [2, 3],
                missing: false,
            },
            RefMeta {
                slot: 1,
                frame_num: 2,
                field_long: [None; 2],
                field_ref: [true; 2],
                poc: [4, 5],
                missing: false,
            },
        ];
        let mut s = slice(0);
        s.field = true;
        s.bottom = true;
        s.frame_num = 2; // curr_pic_num = 5
        s.active_refs = [4; 2];
        // Subtract 2 -> pic_num = 3 (odd => same parity = Bottom of frame 1).
        s.modifications[0] = vec![(0, 1)];
        let (list0, _) = build_lists(&sps(), &s, &meta, 5).unwrap();
        let first = list0[0].unwrap();
        assert_eq!(meta[first.meta_idx as usize].frame_num, 1);
        assert_eq!(first.parity, Parity::Bottom);
    }
}
