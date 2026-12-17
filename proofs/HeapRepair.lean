import HeapBoundary

namespace HeapRepair

open HeapBoundary RollingOrder

-- Compare ring slot IDs by their current errors. Distinct IDs can tie;
-- the weak order is total and transitive, not necessarily antisymmetric.
structure Priority where
  first : Nat → Nat → Bool
  total (a b : Nat) : first a b ∨ first b a
  trans (a b c : Nat) : first a b → first b c → first a c

def maximum (key : Map) : Priority where
  first a b := decide (key a ≥ key b)
  total := by simp; omega
  trans := by simp; omega

def minimum (key : Map) : Priority where
  first a b := decide (key a ≤ key b)
  total := by simp; omega
  trans := by simp; omega

-- Local offsets within one heap. The held slot logically fills the hole,
-- even when the physical array still has a stale value at that position.
structure Cursor where
  slots : Map
  i : Nat

def slide (s : Cursor) (j : Nat) : Cursor := ⟨s.slots ∘ swap s.i j, j⟩
def view (n : Nat) (slots : Map) : Keys := (List.range n).map slots
def parent (c : Nat) := (c - 1) / 2
def Edge (n p c : Nat) := 0 < c ∧ c < n ∧ parent c = p
def Ordered (n : Nat) (r : Priority) (xs : Map) :=
  ∀ p c, Edge n p c → r.first (xs p) (xs c)

-- Deleting the hole must leave the parent above all of its grandchildren
-- through that hole. Ordered edges away from the hole alone are insufficient.
structure Gap (n : Nat) (r : Priority) (s : Cursor) : Prop where
  inside : s.i < n
  away (p c : Nat) : Edge n p c → p ≠ s.i → c ≠ s.i → r.first (s.slots p) (s.slots c)
  across (p c : Nat) : Edge n p s.i → Edge n s.i c → r.first (s.slots p) (s.slots c)

def Incoming (n : Nat) (r : Priority) (s : Cursor) :=
  ∀ p, Edge n p s.i → r.first (s.slots p) (s.slots s.i)

variable {n i j : Nat} {r : Priority} {s t : Cursor}

theorem edge_bounds {p c : Nat} (edge : Edge n p c) : p < c ∧ c < n := by
  unfold Edge parent at edge
  omega

theorem children {p c : Nat} :
    Edge n p c ↔ c < n ∧ (c = 2*p+1 ∨ c = 2*p+2) := by
  unfold Edge parent
  omega

theorem replacement {before : Map} (old : Ordered n r before) (hi : s.i < n)
    (same : ∀ k < n, k ≠ s.i → s.slots k = before k) : Gap n r s := by
  refine ⟨hi, ?_, ?_⟩
  · intro p c e hp hc
    obtain ⟨a, b⟩ := edge_bounds e
    rw [same p (by omega) hp, same c b hc]
    exact old p c e
  · intro p c a b
    have := edge_bounds a
    have := edge_bounds b
    rw [same p (by omega) (by omega), same c (by omega) (by omega)]
    exact r.trans _ _ _ (old p _ a) (old _ c b)

theorem appended (last : s.i = n) (old : Ordered n r s.slots) : Gap (n+1) r s := by
  refine ⟨by omega, ?_, ?_⟩
  · intro p c e _ ne
    exact old p c ⟨e.1, by have := e.2.1; omega, e.2.2⟩
  · intro p c _ e
    have := edge_bounds e
    omega

theorem filled (gap : Gap n r s) (up : Incoming n r s)
    (down : ∀ c, Edge n s.i c → r.first (s.slots s.i) (s.slots c)) :
    Ordered n r s.slots := by
  intro p c e
  by_cases hp : p = s.i
  · subst p; exact down c e
  by_cases hc : c = s.i
  · subst c; exact up p e
  exact gap.away p c e hp hc

private theorem untouched (a : i ≠ s.i) (b : i ≠ j) :
    (slide s j).slots i = s.slots i := by simp [slide, swap, a, b]

private theorem displaced (s : Cursor) (j : Nat) :
    (slide s j).slots s.i = s.slots j := by simp [slide, swap]

theorem held (s : Cursor) (j : Nat) :
    (slide s j).slots j = s.slots s.i := by
  by_cases h : j = s.i <;> simp [slide, swap, h]

theorem parent_step (gap : Gap n r s) (e : Edge n j s.i) : Gap n r (slide s j) := by
  obtain ⟨lt, hi⟩ := edge_bounds e
  refine ⟨Nat.lt_trans lt hi, ?_, ?_⟩
  · intro p c edge hp hc
    change p ≠ j at hp
    change c ≠ j at hc
    have ne : c ≠ s.i := by
      rintro rfl
      exact hp (edge.2.2.symm.trans e.2.2)
    rw [untouched ne hc]
    by_cases atHole : p = s.i
    · subst p; rw [displaced]; exact gap.across _ _ e edge
    rw [untouched atHole hp]
    exact gap.away p c edge atHole ne
  · intro p c a b
    change Edge n p j at a
    change Edge n j c at b
    have := edge_bounds a
    have := edge_bounds b
    rw [untouched (by omega) (by omega)]
    have upper := gap.away _ _ a (by omega) (by omega)
    by_cases hit : c = s.i
    · subst c; rw [displaced]; exact upper
    rw [untouched hit (by omega)]
    exact r.trans _ _ _ upper (gap.away _ _ b (by omega) hit)

-- Choose the left child on equality. With a lone child, the right
-- index fails the bounds test before its slot is read.
def best (n : Nat) (r : Priority) (s : Cursor) :=
  let l := 2*s.i+1
  if l+1 < n ∧ ¬r.first (s.slots l) (s.slots (l+1)) then l+1 else l

theorem best_child (branch : s.i < n/2) (r : Priority) :
    Edge n s.i (best n r s) ∧
    ∀ c, Edge n s.i c → r.first (s.slots (best n r s)) (s.slots c) := by
  have refl (x : Nat) : r.first x x := (r.total x x).elim id id
  simp only [best, children]
  split
  next h =>
    refine ⟨by omega, ?_⟩
    rintro c ⟨_, rfl | rfl⟩
    · exact (r.total _ _).resolve_left h.2
    · exact refl _
  next h =>
    refine ⟨by omega, ?_⟩
    rintro c ⟨hc, rfl | rfl⟩
    · exact refl _
    · exact Classical.byContradiction fun no => h ⟨hc, no⟩

theorem child_step (gap : Gap n r s) (e : Edge n s.i j)
    (wins : ∀ c, Edge n s.i c → r.first (s.slots j) (s.slots c))
    (strict : ¬r.first (s.slots s.i) (s.slots j)) :
    Gap n r (slide s j) ∧ Incoming n r (slide s j) := by
  obtain ⟨lt, hi⟩ := edge_bounds e
  refine ⟨⟨hi, ?_, ?_⟩, ?_⟩
  · intro p c edge hp hc
    change p ≠ j at hp
    change c ≠ j at hc
    have := edge_bounds edge
    by_cases above : p = s.i
    · subst p; rw [displaced, untouched (by omega) hc]; exact wins c edge
    rw [untouched above hp]
    by_cases below : c = s.i
    · subst c; rw [displaced]; exact gap.across _ _ edge e
    rw [untouched below hc]
    exact gap.away _ _ edge above below
  · intro p c a b
    change Edge n p j at a
    change Edge n j c at b
    have same := a.2.2.symm.trans e.2.2
    have := edge_bounds b
    rw [same, displaced, untouched (by omega) (by omega)]
    exact gap.away _ _ b (by omega) (by omega)
  · intro p a
    change Edge n p j at a
    change r.first _ ((slide s j).slots j)
    rw [a.2.2.symm.trans e.2.2, displaced, held]
    exact (r.total _ _).resolve_left strict

-- A witness for the sequence of physical copies. Each step changes
-- exactly two logical positions and keeps the same slot in the new hole.
inductive Walk (n : Nat) : Cursor → Cursor → Prop where
  | stop (s : Cursor) : Walk n s s
  | step {s t : Cursor} {j : Nat} (src : s.i < n) (dst : j < n)
      (diff : s.i ≠ j) (rest : Walk n (slide s j) t) : Walk n s t

theorem append_walk {u : Cursor} (a : Walk n s t) (b : Walk n t u) : Walk n s u := by
  induction a with
  | stop => exact b
  | step src dst diff _ ih => exact .step src dst diff (ih b)

theorem same_slot (moves : Walk n s t) : t.slots t.i = s.slots s.i := by
  induction moves with
  | stop => rfl
  | step _ _ _ _ ih => exact ih.trans (held _ _)

private theorem offsets (hi : i < n) (hj : j < n) :
    ((List.range n).map (swap i j)).Perm (List.range n) := by
  have unique : ((List.range n).map (swap i j)).Nodup := by
    rw [List.Nodup, List.pairwise_iff_getElem]
    intro a b ha hb lt
    simp only [List.length_map, List.length_range] at ha hb
    simp only [List.getElem_map, List.getElem_range]
    intro eq
    have := congrArg (swap i j) eq
    rw [(swap_positions hi hj _ ha).2, (swap_positions hi hj _ hb).2] at this
    omega
  rw [List.perm_ext_iff_of_nodup unique List.nodup_range]
  intro a
  simp only [List.mem_map, List.mem_range]
  constructor
  · rintro ⟨k, hk, rfl⟩
    exact (swap_positions hi hj _ hk).1
  · intro ha
    exact ⟨_, swap_positions hi hj _ ha⟩

theorem slot_permutation (moves : Walk n s t) : (view n t.slots).Perm (view n s.slots) := by
  induction moves with
  | stop => exact .rfl
  | @step s t j src dst _ _ ih =>
    apply ih.trans
    simpa [view, slide] using (offsets src dst).map s.slots

theorem outside_fixed (moves : Walk n s t) (outside : n ≤ i) : t.slots i = s.slots i := by
  induction moves with
  | stop => rfl
  | step src dst _ _ ih => exact ih.trans (untouched (by omega) (by omega))

-- Each iteration can move up only to the parent, or down only to the
-- preferred child. Fuel bounds the mathematical recursion; the Rust loops
-- stop on the index and comparison guards alone.
def rise (r : Priority) : Nat → Cursor → Cursor
  | 0, s => s
  | k+1, s =>
    if 0 < s.i ∧ ¬r.first (s.slots (parent s.i)) (s.slots s.i) then
      rise r k (slide s (parent s.i))
    else s

def sink (n : Nat) (r : Priority) : Nat → Cursor → Cursor
  | 0, s => s
  | k+1, s =>
    if s.i < n/2 ∧ ¬r.first (s.slots s.i) (s.slots (best n r s)) then
      sink n r k (slide s (best n r s))
    else s

theorem ascend (gap : Gap n r s) (k : Nat) (enough : s.i + 1 < 2^(k+1)) :
    let t := rise r k s
    Walk n s t ∧ Gap n r t ∧ Incoming n r t := by
  induction k generalizing s with
  | zero =>
    refine ⟨.stop s, gap, ?_⟩
    intro p e
    change Edge n p s.i at e
    have := edge_bounds e
    omega
  | succ k ih =>
    simp only [rise]
    split
    next move =>
      have e : Edge n (parent s.i) s.i := ⟨move.1, gap.inside, rfl⟩
      have lt := (edge_bounds e).1
      have fuel : parent s.i + 1 < 2^(k+1) := by
        rw [Nat.pow_succ] at enough
        unfold parent
        omega
      obtain ⟨walk, next, top⟩ := ih (parent_step gap e) fuel
      exact ⟨.step gap.inside (Nat.lt_trans lt gap.inside) (by omega) walk, next, top⟩
    next stop =>
      refine ⟨.stop s, gap, ?_⟩
      intro p e
      rw [← e.2.2]
      exact Classical.byContradiction fun no => stop ⟨e.1, no⟩

theorem descend (gap : Gap n r s) (up : Incoming n r s) (k : Nat)
    (enough : n < (s.i+1) * 2^(k+1)) :
    let t := sink n r k s
    Walk n s t ∧ t.i < n ∧ Ordered n r t.slots := by
  induction k generalizing s with
  | zero =>
    refine ⟨.stop s, gap.inside, filled gap up ?_⟩
    intro c e
    rw [sink, children] at e
    omega
  | succ k ih =>
    simp only [sink]
    split
    next move =>
      obtain ⟨e, wins⟩ := best_child move.1 r
      obtain ⟨next, top⟩ := child_step gap e wins move.2
      have fuel : n < (best n r s + 1) * 2^(k+1) := by
        rw [Nat.pow_succ, Nat.mul_comm _ 2, ← Nat.mul_assoc] at enough
        apply Nat.lt_of_lt_of_le enough
        apply Nat.mul_le_mul_right
        rw [children] at e
        omega
      obtain ⟨walk, inside, order⟩ := ih next top fuel
      exact ⟨.step gap.inside e.2.1 (Nat.ne_of_lt (edge_bounds e).1) walk, inside, order⟩
    next stop =>
      refine ⟨.stop s, gap.inside, filled gap up ?_⟩
      intro c edge
      have branch : s.i < n/2 := by rw [children] at edge; omega
      have closed : r.first (s.slots s.i) (s.slots (best n r s)) :=
        Classical.byContradiction fun no => stop ⟨branch, no⟩
      exact r.trans _ _ _ closed ((best_child branch r).2 c edge)

def repair (n : Nat) (r : Priority) (s : Cursor) := sink n r 16 (rise r 16 s)

theorem repaired (gap : Gap n r s) (fits : n ≤ 65536) :
    let t := repair n r s
    Walk n s t ∧ t.i < n ∧ Ordered n r t.slots := by
  have := gap.inside
  obtain ⟨a, next, up⟩ := ascend gap 16 (by omega)
  obtain ⟨b, inside, order⟩ := descend next up 16 (by omega)
  exact ⟨append_walk a b, inside, order⟩

-- Transport the two concluded facts (permutation and parent order) to
-- the list specification used by HeapBoundary.repaired_rank.
theorem key_permutation (moves : Walk n s t) (key : Map) :
    (view n (key ∘ t.slots)).Perm (view n (key ∘ s.slots)) := by
  simpa [view] using (slot_permutation moves).map key

theorem max_edges (key xs : Map) (ok : Ordered n (maximum key) xs) :
    Edges (· ≥ ·) (view n (key ∘ xs)) := by
  intro c hc pos
  simp only [view, List.length_map, List.length_range] at hc
  simp only [view, List.getElem_map, List.getElem_range, Function.comp_apply]
  exact of_decide_eq_true (ok _ _ ⟨pos, hc, rfl⟩)

theorem min_edges (key xs : Map) (ok : Ordered n (minimum key) xs) :
    Edges (· ≤ ·) (view n (key ∘ xs)) := by
  intro c hc pos
  simp only [view, List.length_map, List.length_range] at hc
  simp only [view, List.getElem_map, List.getElem_range, Function.comp_apply]
  exact of_decide_eq_true (ok _ _ ⟨pos, hc, rfl⟩)

theorem rank_after_repair (key : Map) (raw hi : Keys)
    (split : Split raw n (view n (key ∘ s.slots), hi))
    (gap : Gap n (maximum key) s) (fits : n ≤ 65536) :
    (sorted raw)[n-1]? = some (key ((repair n (maximum key) s).slots 0)) := by
  obtain ⟨moves, _, order⟩ := repaired gap fits
  have left := key_permutation moves key
  have edges := max_edges _ _ order
  cases n with
  | zero => exact False.elim (Nat.not_lt_zero _ gap.inside)
  | succ k =>
    rw [view, List.range_succ_eq_map, List.map_cons] at left edges
    exact repaired_rank split left .rfl edges

end HeapRepair
