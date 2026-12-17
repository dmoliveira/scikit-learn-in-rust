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
