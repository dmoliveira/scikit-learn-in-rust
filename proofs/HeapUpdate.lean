import HeapWrites
import Selection

namespace HeapUpdate

open HeapBoundary HeapRepair HeapWrites RollingOrder

-- n positions are live. The rest are allocated but still point to
-- themselves. In particular no earlier sift could move the next arrival.
structure Active (w n : Nat) (a : Tables) : Prop where
  fits : n ≤ w
  bounded : ∀ k < w, a.slots k < w
  idle : ∀ k, n ≤ k → a.slots k = k
  inverse : Inverse w a.slots a.pos (fun _ => False)

-- x is indexed by global heap position, not by ring slot. During an
-- update it is useful to compare the new keys with an old ordered vector
-- even when a warm-up insertion just increased its length.
def Cut (l h : Nat) (x : Map) := ∀ i < l, ∀ j < h, x i ≤ x (l+j)

structure Halves (l h : Nat) (x : Map) : Prop where
  low : Ordered l (maximum id) (region 0 x)
  high : Ordered h (minimum id) (region l x)
  cut : Cut l h x

def Layout (w l h : Nat) (key : Map) (a : Tables) :=
  Active w (l+h) a ∧ Halves l h (key ∘ a.slots)

variable {w n l h i j p : Nat} {a b : Tables} {x key : Map}

theorem live_slot (ok : Active w n a) (hi : i < n) : a.slots i < n := by
  have := ok.fits
  have inside := ok.bounded i (by omega)
  apply Nat.lt_of_not_ge
  intro outside
  have e := ok.inverse.1 i (by omega) _ inside (ok.idle _ outside).symm
  omega

theorem active_permutation (ok : Active w n a) :
    (view n a.slots).Perm (List.range n) := by
  apply (Selection.index_permutation _ _).mp
  refine ⟨by simp [view], ?_, ?_⟩
  · rw [List.Nodup, List.pairwise_iff_getElem]
    intro i j hi hj lt
    simp only [view, List.length_map, List.length_range] at hi hj
    simp only [view, List.getElem_map, List.getElem_range]
    exact fun eq => (Nat.ne_of_lt lt)
      (ok.inverse.1 i (Nat.lt_of_lt_of_le hi ok.fits) j (Nat.lt_of_lt_of_le hj ok.fits) eq)
  · intro k hk
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hk
    exact live_slot ok (List.mem_range.mp hi)

-- `locate` starts at a heap position. Expiry starts at an arbitrary
-- ring slot, so the reverse implication really does need surjectivity.
theorem position (ok : Active w n a) (hi : i < n) :
    a.pos i < n ∧ a.slots (a.pos i) = i := by
  have mem := (active_permutation ok).symm.subset (List.mem_range.mpr hi)
  obtain ⟨k, hk, rfl⟩ := List.mem_map.mp mem
  have lt := List.mem_range.mp hk
  rw [(locate ok.inverse (Nat.lt_of_lt_of_le lt ok.fits)).1]
  exact ⟨lt, rfl⟩

theorem activate (ok : Active w n a) (room : n < w) :
    Active w (n+1) a ∧ a.pos n = n := by
  refine ⟨⟨room, ok.bounded, fun k hk => ok.idle k (by omega), ok.inverse⟩, ?_⟩
  simpa only [ok.idle n (Nat.le_refl _)] using (locate ok.inverse room).1

theorem split_layout (ok : Layout w l h key a) {raw : Keys}
    (same : (view (l+h) key).Perm raw) :
    Split raw l (view l (key ∘ region 0 a.slots), view h (key ∘ region l a.slots)) := by
  refine ⟨by simp [view], ?_, ?_⟩
  · have perm := ((active_permutation ok.1).map key).trans same
    rw [show view (l+h) a.slots = view l (region 0 a.slots) ++ view h (region l a.slots) by
      rw [show region 0 a.slots = a.slots by funext k; simp [region]]
      simp only [view, List.range_add, List.map_append, List.map_map]
      rfl] at perm
    simpa only [view, List.map_append, List.map_map] using perm
  · intro y hy z hz
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hy
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hz
    simpa only [Function.comp_apply, region, Nat.zero_add] using
      ok.2.cut i (List.mem_range.mp hi) j (List.mem_range.mp hj)

theorem root_rank (ok : Layout w l h key a) (pos : 0 < l) {raw : Keys}
    (same : (view (l+h) key).Perm raw) :
    (sorted raw)[l-1]? = some (key (a.slots 0)) := by
  have part := split_layout ok same
  have edges := max_edges key (region 0 a.slots) ok.2.low
  cases l with
  | zero => omega
  | succ k =>
    rw [view, List.range_succ_eq_map, List.map_cons] at edges
    exact repaired_rank part (by rw [view, List.range_succ_eq_map, List.map_cons]; exact .rfl)
      .rfl edges

private theorem dominates {r : Priority} (order : Ordered n r x) (hi : i < n) :
    r.first (x 0) (x i) := by
  induction i using Nat.strongRecOn with
  | ind i ih =>
    by_cases zero : i = 0
    · subst i; exact (r.total _ _).elim id id
    have lt : parent i < i := by unfold parent; omega
    exact r.trans _ _ _ (ih _ lt (by omega)) (order _ _ ⟨by omega, hi, rfl⟩)

theorem low_root (old : Halves l h x) (hi : i < l) : x i ≤ x 0 := by
  simpa [maximum, region] using dominates old.low hi

theorem high_root (old : Halves l h x) (hj : j < h) : x l ≤ x (l+j) := by
  simpa [minimum, region] using dominates old.high hj

-- A change to a ring key need not change the slot array at all. Apply
-- replacement to the *keys at the positions*, then lift the comparison
-- facts to the slot IDs that the repair loops actually copy.
theorem low_gap (old : Halves l h x) (hi : i < l)
    (same : ∀ k < l, k ≠ i → key (a.slots k) = x k) :
    Gap l (maximum key) ⟨region 0 a.slots, i⟩ := by
  have g : Gap l (maximum id) ⟨key ∘ region 0 a.slots, i⟩ := by
    apply replacement old.low hi
    simpa [region] using same
  exact ⟨hi, g.away, g.across⟩

theorem high_gap (old : Halves l h x) (hj : j < h)
    (same : ∀ k < h, k ≠ j → key (a.slots (l+k)) = x (l+k)) :
    Gap h (minimum key) ⟨region l a.slots, j⟩ := by
  have g : Gap h (minimum id) ⟨key ∘ region l a.slots, j⟩ := replacement old.high hj same
  exact ⟨hj, g.away, g.across⟩

private theorem member {u v : Map} (moves : (view n u).Perm (view n v)) (hi : i < n) :
    ∃ j < n, v j = u i := by
  have mem := moves.subset (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
  simpa [view] using mem

theorem preserve_cut (sep : Cut l h (key ∘ a.slots))
    (left : (view l (region 0 b.slots)).Perm (view l (region 0 a.slots)))
    (right : (view h (region l b.slots)).Perm (view h (region l a.slots))) :
    Cut l h (key ∘ b.slots) := by
  intro i hi j hj
  obtain ⟨p, hp, ep⟩ := member left hi
  obtain ⟨q, hq, eq⟩ := member right hj
  simp only [region, Nat.zero_add] at ep eq
  simpa only [Function.comp_apply, ep, eq] using sep p hp q hq

private theorem ordered_same {r : Priority} {u v : Map} (old : Ordered n r u)
    (same : ∀ k < n, v k = u k) : Ordered n r v := by
  intro i j e
  have := edge_bounds e
  rw [same i (by omega), same j (by omega)]
  exact old i j e

-- If no exchange is needed only one heap is repaired. The other half
-- keeps both its order and its exact positions, including when empty.
theorem only_low (limit : w ≤ 65536) (live : Active w (l+h) a) (old : Halves l h x)
    (hi : i < l) (same : ∀ k < l+h, k ≠ i → key (a.slots k) = x k)
    (sep : Cut l h (key ∘ a.slots)) :
    Layout w l h key (write 0 l (maximum key) i a) := by
  let b := write 0 l (maximum key) i a
  have fit := live.fits
  have done : Result w 0 l (maximum key) (fun _ => False) a b := by
    apply repair_writes limit (by omega) live.bounded
    · exact ⟨live.inverse.1, fun k hk _ => (locate live.inverse hk).1⟩
    · exact low_gap old hi (fun k hk => same k (by omega))
  have fixed (k : Nat) : b.slots (l+k) = a.slots (l+k) := done.frame _ (.inr (by omega))
  refine ⟨⟨fit, done.bounded, ?_, done.inverse⟩, done.order, ?_, preserve_cut sep done.perm ?_⟩
  · exact fun k hk => (done.frame k (.inr (by omega))).trans (live.idle k hk)
  · apply ordered_same old.high
    intro k hk
    exact (congrArg key (fixed k)).trans (same _ (by omega) (by omega))
  · rw [show region l b.slots = region l a.slots from funext fixed]

theorem only_high (limit : w ≤ 65536) (live : Active w (l+h) a) (old : Halves l h x)
    (hj : j < h) (same : ∀ k < l+h, k ≠ l+j → key (a.slots k) = x k)
    (sep : Cut l h (key ∘ a.slots)) :
    Layout w l h key (write l h (minimum key) j a) := by
  let b := write l h (minimum key) j a
  have done : Result w l h (minimum key) (fun _ => False) a b := by
    apply repair_writes limit live.fits live.bounded
    · exact ⟨live.inverse.1, fun k hk _ => (locate live.inverse hk).1⟩
    · exact high_gap old hj (fun k hk ne => same _ (by omega) (by omega))
  have fixed (k : Nat) (hk : k < l) : region 0 b.slots k = region 0 a.slots k :=
    done.frame _ (.inl (by omega))
  refine ⟨⟨live.fits, done.bounded, ?_, done.inverse⟩, ?_, done.order, preserve_cut sep ?_ done.perm⟩
  · exact fun k hk => (done.frame k (.inr hk)).trans (live.idle k hk)
  · apply ordered_same old.low
    intro k hk
    exact (congrArg key (fixed k hk)).trans (same _ (by omega) (by omega))
  · exact .of_eq (List.map_congr_left fun k hk => fixed k (List.mem_range.mp hk))

-- The two changed positions swap without writing either inverse entry.
-- All other keys are old keys. Bound the two new boundary values against
-- the unchanged entries before invoking the two physical repairs.
theorem exchanged (limit : w ≤ 65536) (live : Active w (l+h) a) (old : Halves l h x)
    (hi : i < l) (hj : j < h)
    (same : ∀ k < l+h, k ≠ i → k ≠ l+j → key (a.slots k) = x k)
    (strict : key (a.slots (l+j)) < key (a.slots i))
    (lower : ∀ k < l, x k ≤ key (a.slots i))
    (upper : ∀ k < h, key (a.slots (l+j)) ≤ x (l+k)) :
    Layout w l h key (both l h key i j a) := by
  let c := cross l i j a
  have left (k) (hk : k < l) :
      key (c.slots k) = if k = i then key (a.slots (l+j)) else x k := by
    have ne : k ≠ l+j := by omega
    by_cases e : k = i
    · simp [c, cross, swap, e]
    · simp [c, cross, swap, ne, e, same k (by omega) e ne]
  have right (k) (hk : k < h) :
      key (c.slots (l+k)) = if k = j then key (a.slots i) else x (l+k) := by
    have ne : l+k ≠ i := by omega
    by_cases e : k = j
    · subst k; simp [c, cross, swap, ne]
    · simp [c, cross, swap, ne, e, same (l+k) (by omega) ne (by omega)]
  have lo := low_gap (a := c) (key := key) old hi
    (fun k hk ne => (left k hk).trans (ite_eq_right ne))
  have up := high_gap (a := c) (key := key) old hj
    (fun k hk ne => (right k hk).trans (ite_eq_right ne))
  have sep : Cut l h (key ∘ c.slots) := by
    intro k hk m hm
    rw [Function.comp_apply, Function.comp_apply, left k hk, right m hm]
    split <;> split
    · exact Nat.le_of_lt strict
    · exact upper m hm
    · exact lower k hk
    · exact old.cut k hk m hm
  obtain ⟨inv, bound, frame, ol, oh, pl, ph⟩ :=
    crossed_writes limit live.fits live.bounded live.inverse lo up
  exact ⟨⟨live.fits, bound, fun k hk => (frame k hk).trans (live.idle k hk), inv⟩,
    ol, oh, preserve_cut sep pl ph⟩

-- l is the active low length min(rank, n); h = n-rank. The upper
-- position is local to its heap in `both` and `write`.
def adjust (l h : Nat) (key : Map) (p : Nat) (a : Tables) :=
  if p < l then
    if 0 < h ∧ key (a.slots l) < key (a.slots p) then both l h key p 0 a
    else write 0 l (maximum key) p a
  else
    if key (a.slots p) < key (a.slots 0) then both l h key 0 (p-l) a
    else write l h (minimum key) (p-l) a

theorem changed_low (limit : w ≤ 65536) (live : Active w (l+h) a) (old : Halves l h x)
    (hi : i < l) (same : ∀ k < l+h, k ≠ i → key (a.slots k) = x k) :
    Layout w l h key (adjust l h key i a) := by
  rw [adjust, ite_eq_left hi]
  split
  next hit =>
    have hj := hit.1
    have eq := same l (by omega) (by omega)
    apply exchanged limit live old hi hj (fun k hk ne _ => same k hk ne) hit.2
    · intro k hk
      exact Nat.le_trans (old.cut k hk 0 hj) (eq ▸ Nat.le_of_lt hit.2 : x l ≤ key (a.slots i))
    · intro k hk
      rw [Nat.add_zero, eq]
      exact high_root old hk
  next skip =>
    apply only_low limit live old hi same
    intro k hk m hm
    have far := same (l+m) (by omega) (by omega)
    rw [Function.comp_apply, Function.comp_apply, far]
    by_cases atHole : k = i
    · rw [atHole]
      have eq := same l (by omega) (by omega)
      have := high_root old hm
      omega
    · rw [same k (by omega) atHole]
      exact old.cut k hk m hm

theorem changed_high (limit : w ≤ 65536) (live : Active w (l+h) a) (old : Halves l h x)
    (pos : 0 < l) (hj : j < h)
    (same : ∀ k < l+h, k ≠ l+j → key (a.slots k) = x k) :
    Layout w l h key (adjust l h key (l+j) a) := by
  rw [adjust, ite_eq_right (by omega), Nat.add_sub_cancel_left]
  have eq := same 0 (by omega) (by omega)
  split
  next hit =>
    apply exchanged limit live old pos hj (fun k hk _ ne => same k hk ne) hit
    · rw [eq]
      exact fun _ hk => low_root old hk
    · intro k hk
      have := old.cut 0 pos k hk
      omega
  next skip =>
    apply only_high limit live old hj same
    intro k hk m hm
    rw [Function.comp_apply, Function.comp_apply, same k (by omega) (by omega)]
    by_cases atHole : m = j
    · rw [atHole]
      have := low_root old hk
      omega
    · rw [same (l+m) (by omega) (by omega)]
      exact old.cut k hk m hm

theorem adjusted (limit : w ≤ 65536) (live : Active w (l+h) a) (old : Halves l h x)
    (pos : 0 < l) (inside : p < l+h)
    (same : ∀ k < l+h, k ≠ p → key (a.slots k) = x k) :
    Layout w l h key (adjust l h key p a) := by
  by_cases lo : p < l
  · exact changed_low limit live old lo same
  · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_gt lo)
    exact changed_high limit live old pos (by omega) same

-- During warm-up extend the *proof's* old vector by a dummy key.
-- Zero is safe at a new max-heap leaf, an upper bound at a min-heap
-- leaf. The implementation never reads a key from an unfilled slot.
theorem extend_low (old : Halves l 0 x) :
    Halves (l+1) 0 (put x l 0) := by
  refine ⟨?_, by simp [Ordered, Edge], by simp [Cut]⟩
  intro p c edge
  obtain ⟨lt, hc⟩ := edge_bounds edge
  by_cases last : c = l
  · simp [maximum, region, put, last]
  · have e := old.low p c ⟨edge.1, by omega, edge.2.2⟩
    simpa [region, put, last, show p ≠ l by omega] using e

theorem extend_high (old : Halves l h x) :
    ∃ y, Halves l (h+1) y ∧ ∀ k < l+h, y k = x k := by
  let top := (0 :: view (l+h) x).max (by simp)
  have bound (k) (hk : k < l+h) : x k ≤ top :=
    List.le_max_of_mem (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨k, List.mem_range.mpr hk, rfl⟩))
  let y := put x (l+h) top
  have same (k) (hk : k < l+h) : y k = x k := ite_eq_right (Nat.ne_of_lt hk)
  have last : y (l+h) = top := by simp [y, put]
  refine ⟨y, ⟨ordered_same old.low (fun k hk => same _ (by omega)), ?_, ?_⟩, same⟩
  · intro p c edge
    obtain ⟨lt, hc⟩ := edge_bounds edge
    change (minimum id).first (y (l+p)) (y (l+c))
    rw [same (l+p) (by omega)]
    by_cases atEnd : c = h
    · rw [atEnd, last]
      exact decide_eq_true (bound _ (by omega))
    · rw [same (l+c) (by omega)]
      exact old.high p c ⟨edge.1, by omega, edge.2.2⟩
  · intro i hi j hj
    rw [same i (by omega)]
    by_cases atEnd : j = h
    · rw [atEnd, last]; exact bound i (by omega)
    · rw [same (l+j) (by omega)]; exact old.cut i hi j (by omega)

variable {rank slot m : Nat}

theorem warm_order (old : Halves (min rank n) (n-rank) x) :
    ∃ y, Halves (min rank (n+1)) (n+1-rank) y ∧ ∀ k < n, y k = x k := by
  by_cases early : n < rank
  · rw [Nat.min_eq_right (by omega), Nat.sub_eq_zero_of_le (by omega)] at old ⊢
    exact ⟨_, extend_low old, fun k hk => ite_eq_right (Nat.ne_of_lt hk)⟩
  · rw [Nat.min_eq_left (by omega)] at old ⊢
    rw [show n+1-rank = n-rank+1 by omega]
    obtain ⟨y, kept, same⟩ := extend_high old
    exact ⟨y, kept, fun k hk => same k (by omega)⟩

-- Literal guards from Heaps::update. low and high are global positions;
-- cross and write take offsets relative to the start of each heap.
def update (rank n : Nat) (key : Map) (slot : Nat) (a : Tables) :=
  let p := a.pos slot
  let low := if p < rank then p else 0
  let high := if p < rank then rank else p
  let crossed := high < n ∧ key (a.slots high) < key (a.slots low)
  let b := if crossed then cross rank low (high-rank) a else a
  let c := if p < rank ∨ crossed then write 0 (min rank n) (maximum key) low b else b
  if rank ≤ p ∨ crossed then write rank (n-rank) (minimum key) (high-rank) c else c

theorem dispatch (inside : a.pos slot < n) (rank : Nat) (key : Map) :
    update rank n key slot a =
      adjust (min rank n) (n-rank) key (a.pos slot) a := by
  by_cases lo : a.pos slot < rank
  · have skip : ¬rank ≤ a.pos slot := by omega
    by_cases high : rank < n
    · have pos : 0 < n-rank := by omega
      by_cases c : key (a.slots rank) < key (a.slots (a.pos slot)) <;>
        simp [update, adjust, both, lo, skip, high, c, Nat.min_eq_left (Nat.le_of_lt high), pos]
    · have le : n ≤ rank := by omega
      simp [update, adjust, lo, skip, high, inside, Nat.min_eq_right le, Nat.sub_eq_zero_of_le le]
  · have le : rank ≤ a.pos slot := by omega
    by_cases c : key (a.slots (a.pos slot)) < key (a.slots 0) <;>
      simp [update, adjust, both, lo, le, inside, c, Nat.min_eq_left (show rank ≤ n by omega)]

def Indexed (w rank n : Nat) (key : Map) (a : Tables) :=
  Active w n a ∧ Halves (min rank n) (n-rank) (key ∘ a.slots)

theorem initial (w rank : Nat) (key : Map) : Indexed w rank 0 key ⟨id, id⟩ := by
  refine ⟨⟨Nat.zero_le _, fun _ hk => hk, fun _ _ => rfl, initial_maps w⟩, ?_⟩
  constructor <;> simp [Ordered, Edge, Cut]

-- The change is specified at a *ring* address. Only the inverse lookup
-- determines which path(s) are repaired. Growth and full replacement
-- supply all premises of adjusted; no split or gap is assumed on output.
theorem updated {before : Map} (limit : w ≤ 65536) (pos : 0 < rank)
    (prior : Indexed w rank n before a) (fits : m ≤ w)
    (change : (m = n ∧ slot < n) ∨ (m = n+1 ∧ slot = n))
    (same : ∀ k < n, k ≠ slot → key k = before k) :
    Indexed w rank m key (update rank m key slot a) := by
  have ready : ∃ x, Active w m a ∧ Halves (min rank m) (m-rank) x ∧
      ∀ k < m, k ≠ a.pos slot → k < n ∧ x k = before (a.slots k) := by
    rcases change with ⟨rfl, _⟩ | ⟨rfl, rfl⟩
    · exact ⟨_, prior.1, prior.2, fun _ hk _ => ⟨hk, rfl⟩⟩
    · obtain ⟨live, last⟩ := activate prior.1 fits
      obtain ⟨y, order, keep⟩ := warm_order prior.2
      exact ⟨y, live, order, fun k hk ne => ⟨by omega, keep k (by omega)⟩⟩
  obtain ⟨x, live, order, keep⟩ := ready
  have inside := (position live (i := slot) (by omega)).1
  have size : min rank m + (m-rank) = m := by omega
  rw [dispatch inside]
  have done := adjusted (key := key) (p := a.pos slot) limit
    (show Active w (min rank m + (m-rank)) a by rw [size]; exact live)
    order (by omega) (by omega) (by
      intro k hk ne
      obtain ⟨active, eq⟩ := keep k (by omega) ne
      have diff : a.slots k ≠ slot := fun e =>
        ne ((locate live.inverse (i := k) (by omega)).1.symm.trans (congrArg a.pos e))
      exact (same _ (live_slot prior.1 active) diff).trans eq.symm)
  exact ⟨by simpa only [size] using done.1, done.2⟩

end HeapUpdate
