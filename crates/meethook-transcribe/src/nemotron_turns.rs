//! Turning `transcribe-cpp`'s speaker segments into speaker turns.
//!
//! The diarizer returns segments that come from a plain per-frame probability above 0.5: no
//! hysteresis, no gap merge and no minimum length. Thresholded that way the model splits one
//! speaker into many tiny segments (436 segments for 134 turns on a 10 minute meeting).
//! [`slot_turns`] merges short gaps within a slot and drops short blips. Slots are handled
//! independently, so two slots that are active at once give two overlapping turns; that
//! overlap is kept on purpose, because it is what later shows two voices belong to different
//! people.
//!
//! The previous engine decoded raw probabilities with an enter threshold of 0.5 and a stay
//! threshold of 0.25 (doc-015). The binding does not expose probabilities, so the stay
//! threshold is gone; decision-016 records how much speech that cost.

use transcribe_cpp::SpeakerSegment;

/// Gaps up to and including this many seconds between two segments of one slot are merged, and
/// the gap counts as speech. doc-015 measured, on two 5-minute windows, raw turn counts falling
/// from 83 to 46 and from 24 to 18 (with the minimum length below) with no loss of agreement
/// with pyannote's speech map (F1 about 0.84-0.93). On a 40 minute real track gap 0 / 0.5 /
/// 1.0 / 1.5 s gave 598 / 485 / 378 / 308 turns: the gap is the knob that moves the count.
pub(crate) const MERGE_GAP_S: f64 = 1.0;

/// Merged turns shorter than this many seconds are dropped (a turn of exactly this length is
/// kept). Merging happens first, as in doc-015.
const MIN_TURN_S: f64 = 0.5;

/// One speech turn of one Nemotron slot, in seconds into the speaker track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotTurn {
    pub start_s: f64,
    pub end_s: f64,
    /// 0-based: `transcribe-cpp`'s 1-based `speaker_id` minus one. Only a sort key and an
    /// identity within one track; nothing outside this crate reads it.
    pub slot: usize,
}

/// Merges and filters `segments` into turns, ordered by start then slot.
///
/// Segments with no attribution (`speaker_id` below 1) or no length are ignored. Segments of
/// one slot that overlap or sit within [`MERGE_GAP_S`] of each other become one turn, and the
/// merge runs before the [`MIN_TURN_S`] filter so two short neighbours can survive together.
pub fn slot_turns(segments: &[SpeakerSegment]) -> Vec<SlotTurn> {
    let mut rows: Vec<(usize, i64, i64)> = segments
        .iter()
        .filter(|s| s.speaker_id >= 1 && s.t1_ms > s.t0_ms)
        .map(|s| ((s.speaker_id - 1) as usize, s.t0_ms, s.t1_ms))
        .collect();
    rows.sort();

    // Whole milliseconds, so the comparisons against the thresholds do not depend on float noise.
    let merge_gap_ms = (MERGE_GAP_S * 1000.0).round() as i64;
    let min_len_ms = (MIN_TURN_S * 1000.0).round() as i64;

    let mut merged: Vec<(usize, i64, i64)> = Vec::new();
    for (slot, start, end) in rows {
        match merged.last_mut() {
            Some(last) if last.0 == slot && start - last.2 <= merge_gap_ms => {
                last.2 = last.2.max(end);
            }
            _ => merged.push((slot, start, end)),
        }
    }

    let mut turns: Vec<SlotTurn> = merged
        .into_iter()
        .filter(|&(_, s, e)| e - s >= min_len_ms)
        .map(|(slot, s, e)| SlotTurn {
            start_s: s as f64 / 1000.0,
            end_s: e as f64 / 1000.0,
            slot,
        })
        .collect();
    turns.sort_by(|a, b| a.start_s.total_cmp(&b.start_s).then(a.slot.cmp(&b.slot)));
    turns
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(speaker_id: i32, t0_ms: i64, t1_ms: i64) -> SpeakerSegment {
        SpeakerSegment {
            t0_ms,
            t1_ms,
            speaker_id,
            p: f32::NAN,
        }
    }

    fn spans(turns: &[SlotTurn]) -> Vec<(f64, f64, usize)> {
        turns.iter().map(|t| (t.start_s, t.end_s, t.slot)).collect()
    }

    #[test]
    fn a_gap_of_exactly_the_merge_gap_merges() {
        let s = [seg(3, 0, 1000), seg(3, 2000, 3000)];
        assert_eq!(spans(&slot_turns(&s)), [(0.0, 3.0, 2)]);
    }

    #[test]
    fn a_gap_just_over_the_merge_gap_splits() {
        let s = [seg(3, 0, 1000), seg(3, 2001, 3001)];
        assert_eq!(spans(&slot_turns(&s)), [(0.0, 1.0, 2), (2.001, 3.001, 2)]);
    }

    #[test]
    fn a_gap_just_under_the_merge_gap_merges() {
        let s = [seg(1, 0, 1000), seg(1, 1990, 2990)];
        assert_eq!(spans(&slot_turns(&s)), [(0.0, 2.99, 0)]);
    }

    #[test]
    fn a_turn_under_the_minimum_is_dropped_and_one_at_it_is_kept() {
        let s = [seg(4, 0, 490), seg(4, 5000, 5500)];
        assert_eq!(spans(&slot_turns(&s)), [(5.0, 5.5, 3)]);
    }

    #[test]
    fn two_short_segments_merge_before_the_minimum_is_applied() {
        let s = [seg(4, 0, 300), seg(4, 400, 700)];
        assert_eq!(spans(&slot_turns(&s)), [(0.0, 0.7, 3)]);
    }

    #[test]
    fn overlapping_and_contained_segments_of_one_slot_become_one_turn() {
        let s = [seg(1, 0, 3000), seg(1, 1000, 2000), seg(1, 2500, 4000)];
        assert_eq!(spans(&slot_turns(&s)), [(0.0, 4.0, 0)]);
    }

    #[test]
    fn segments_are_merged_per_slot_not_across_slots() {
        // Interleaved in time, so a merge that ignored the slot would join them.
        let s = [seg(1, 0, 1000), seg(2, 1200, 2200), seg(1, 1500, 2500)];
        assert_eq!(spans(&slot_turns(&s)), [(0.0, 2.5, 0), (1.2, 2.2, 1)]);
    }

    #[test]
    fn overlapping_slots_give_overlapping_turns_ordered_by_start() {
        let s = [seg(2, 2000, 5000), seg(6, 0, 3000)];
        let turns = slot_turns(&s);
        assert_eq!(spans(&turns), [(0.0, 3.0, 5), (2.0, 5.0, 1)]);
        assert!(turns[0].end_s > turns[1].start_s);
    }

    #[test]
    fn unattributed_and_empty_segments_are_ignored() {
        let s = [seg(0, 0, 5000), seg(-1, 0, 5000), seg(1, 3000, 3000)];
        assert!(slot_turns(&s).is_empty());
        assert!(slot_turns(&[]).is_empty());
    }

    #[test]
    fn input_order_does_not_matter() {
        let s = [seg(1, 2000, 3000), seg(1, 0, 1000)];
        assert_eq!(spans(&slot_turns(&s)), [(0.0, 3.0, 0)]);
    }
}
