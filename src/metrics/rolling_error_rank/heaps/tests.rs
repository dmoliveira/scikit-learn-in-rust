use super::{Heaps, Ordering};

// Start from every ordered layout, including heaps that warm-up in time
// order might never produce. Check the final edges and inverse directly,
// without computing or replaying a sift path.
#[test]
fn one_hole_in_every_small_ordered_heap() {
    let keys = [-0., 0., f64::from_bits(1)];
    let (mut layouts, mut up, mut down, mut stay) = (0, 0, 0, 0);
    let (mut tied, mut lone) = (0, 0);
    for n in 1..=10 {
        let base = 3;
        let end = base + n;
        let mut initial = Heaps::new(end + 1);
        initial.slots.reverse();
        initial.positions.reverse();
        let slot = |i: usize| initial.slots[base + i] as usize;
        let mut errors = vec![0.; end + 1];
        for mut code in 0..keys.len().pow(n as u32) {
            for i in 0..n {
                errors[slot(i)] = keys[code % keys.len()];
                code /= keys.len();
            }
            for priority in [Ordering::Greater, Ordering::Less] {
                let valid = |heap: &Heaps, values: &[f64]| {
                    let key = |i: usize| values[heap.slots[base + i] as usize];
                    (1..n).all(|i| key(i).total_cmp(&key((i - 1) / 2)) != priority)
                };
                if !valid(&initial, &errors) {
                    continue;
                }
                layouts += 1;
                for i in 0..n {
                    let old = errors[slot(i)];
                    for x in keys.into_iter().chain([f64::MAX]) {
                        errors[slot(i)] = x;
                        let mut heap = initial.clone();
                        // A boundary exchange can leave the held slot's
                        // inverse stale, even if repair makes no moves.
                        heap.positions[slot(i)] = u16::MAX;
                        heap.repair(&errors, base..end, base + i, priority);
                        assert!(valid(&heap, &errors));
                        for (p, &id) in heap.slots.iter().enumerate() {
                            assert_eq!(heap.positions[id as usize] as usize, p);
                            if !(base..end).contains(&p) {
                                assert_eq!(id, initial.slots[p]);
                            }
                        }
                        let at = heap.positions[slot(i)] as usize;
                        match at.cmp(&(base + i)) {
                            Ordering::Less => up += 1,
                            Ordering::Equal => stay += 1,
                            Ordering::Greater => {
                                down += 1;
                                let left = 2 * i + 1;
                                if left + 1 == n {
                                    lone += 1;
                                } else if errors[slot(left)].to_bits()
                                    == errors[slot(left + 1)].to_bits()
                                {
                                    tied += 1;
                                    assert_eq!(heap.slots[base + i] as usize, slot(left));
                                }
                            }
                        }
                    }
                    errors[slot(i)] = old;
                }
            }
        }
    }
    assert_eq!((layouts, up, down, stay), (6176, 43_740, 46_895, 130_613));
    assert_eq!((tied, lone), (17_855, 4326));
}

#[test]
fn last_slot_can_cross_all_sixteen_edges_in_both_directions() {
    let n = 65_536;
    let mut heap = Heaps::new(n);
    let mut errors = vec![1.; n];
    errors[n - 1] = 2.;
    heap.repair(&errors, 0..n, n - 1, Ordering::Greater);
    assert_eq!(heap.slots[0], u16::MAX);
    heap.check_layout(&errors, n);
    // All children tie. Preferring the left one returns to the sole
    // depth-16 position, exercising the final single-child comparison.
    errors[n - 1] = 0.;
    heap.repair(&errors, 0..n, 0, Ordering::Greater);
    assert_eq!(heap.positions[n - 1], u16::MAX);
    heap.check_layout(&errors, n);
}

// Compare physical maps, including inactive entries and tie decisions,
// to the executable Lean model. Check both ranks against raw suffixes too:
// matching a model's private layout alone would not validate the answer.
#[test]
#[ignore = "requires cargo xtask proofs and the pinned Lake toolchain"]
fn lean_heap_streams_match_each_write_and_restart() {
    use super::super::{Index, RollingErrorRank};
    use std::process::Command;

    let output = Command::new("lake")
        .args(["env", "lean", "--run", "benchmarks/check_heap_stream.lean"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let alphabet = [-0., 0., f64::from_bits(1), f64::MAX];
    let mut seen = std::collections::BTreeSet::new();
    let (mut checks, mut changed) = (0, 0);
    type Trace = Vec<Vec<usize>>;
    type Case = (usize, usize, Vec<usize>, Vec<usize>, Trace, Trace);
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let (w, rank, mut past, more, live, loaded): Case = serde_json::from_str(line).unwrap();
        let raw = past[past.len() - w..].to_vec();
        assert!((1..=6).contains(&w) && (1..=w).contains(&rank) && raw.iter().all(|&x| x < 3));
        assert!(seen.insert((w, rank, raw.clone())));
        // Exclude the cursor, answer and physical ring from this count.
        changed += usize::from(live[past.len()][2 + w..] != loaded[0][2 + w..]);
        let mut check = |rows: &[usize], start: usize, trace: Trace| {
            let mut state = RollingErrorRank::new(w, rank).unwrap();
            state.index = Index::Heaps(Heaps::new(w));
            assert_eq!(trace.len(), rows.len() - start + 1);
            let mut frames = trace.into_iter();
            for end in 0..=rows.len() {
                if end > 0 {
                    state.partial_fit_one(alphabet[rows[end - 1]]).unwrap();
                }
                if end < start {
                    continue;
                }
                let Index::Heaps(heaps) = &state.index else {
                    unreachable!()
                };
                let tail = &rows[end.saturating_sub(w)..end];
                let mut sorted = tail.to_vec();
                sorted.sort_unstable();
                let expected = (end >= w).then(|| sorted[rank - 1]);
                let bits = |i: usize| alphabet[i].to_bits();
                assert_eq!(state.value().map(f64::to_bits), expected.map(bits));
                let actual = state.errors().map(f64::to_bits);
                assert!(actual.eq(tail.iter().copied().map(bits)));
                let mut frame = vec![state.errors.oldest, expected.unwrap_or(4)];
                for x in &state.errors.values {
                    frame.push((0..4).find(|&i| bits(i) == x.to_bits()).unwrap());
                }
                let maps = heaps.slots.iter().chain(heaps.positions.iter());
                frame.extend(maps.map(|&i| i as usize));
                let model = frames.next().unwrap();
                assert_eq!(frame, model, "w={w} rank={rank} rows={rows:?} end={end}");
                checks += 1;
            }
        };
        past.extend_from_slice(&more);
        check(&past, 0, live);
        // Force small-window heaps on the chronological checkpoint too.
        // This exercises the same prefix inserts as the large-window loader.
        check(&[raw, more].concat(), w, loaded);
    }
    let total = (1..=6).map(|w| w * 3_usize.pow(w as u32)).sum::<usize>();
    assert_eq!(seen.len(), total);
    assert!(changed > 0);
    println!("{checks} heap states; {changed} different layouts on restart among {total} streams");
}
