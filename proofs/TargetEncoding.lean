import Stratified

namespace TargetEncoding

-- Rows are in (fold, original index) order, either for the full column
-- or just one category. Fold IDs need not be contiguous within a category.
structure Run where
  key : Nat
  rows : List Nat

-- Group adjacent equal fold IDs. No empty group is stored.
def runs (fold : Nat → Nat) : List Nat → List Run
  | [] => []
  | i :: rest =>
    match runs fold rest with
    | [] => [⟨fold i, [i]⟩]
    | b :: bs =>
      if fold i = b.key then ⟨b.key, i :: b.rows⟩ :: bs
      else ⟨fold i, [i]⟩ :: b :: bs

def Sorted (fold : Nat → Nat) (rows : List Nat) :=
  rows.Pairwise (fun i j => fold i ≤ fold j)

theorem fold_runs (fold : Nat → Nat) (rows : List Nat) (sorted : Sorted fold rows) :
    let gs := runs fold rows
    gs.flatMap Run.rows = rows ∧ (gs.map Run.key).Pairwise (· < ·) ∧
      ∀ g ∈ gs, g.rows ≠ [] ∧ ∀ i ∈ g.rows, fold i = g.key := by
  induction rows with
  | nil => simp [runs]
  | cons i rows ih =>
    obtain ⟨least, tail⟩ := List.pairwise_cons.mp sorted
    obtain ⟨flat, order, constant⟩ := ih tail
    rw [runs]
    cases h : runs fold rows with
    | nil =>
      rw [h] at flat
      simp [← flat]
    | cons b bs =>
      rw [h] at flat order constant
      obtain ⟨nonempty, key⟩ := constant b List.mem_cons_self
      have later := fun g hg => constant g (List.mem_cons_of_mem b hg)
      have le : fold i ≤ b.key := by
        obtain ⟨j, hj⟩ := List.exists_mem_of_ne_nil _ nonempty
        rw [← key j hj]
        exact least j (flat ▸ List.mem_flatMap_of_mem List.mem_cons_self hj)
      simp only [List.flatMap_cons] at flat
      by_cases same : fold i = b.key
      · simp [same, flat] at order ⊢
        exact ⟨order, key, later⟩
      · have lt := Nat.lt_of_le_of_ne le same
        have before : ∀ k ∈ (b :: bs).map Run.key, fold i < k := by
          intro k hk
          rcases List.mem_cons.mp hk with rfl | mem
          · exact lt
          · exact Nat.lt_trans lt ((List.pairwise_cons.mp order).1 k mem)
        simp only [ite_eq_right same, List.flatMap_cons, flat, List.singleton_append, List.map_cons]
        exact ⟨trivial, List.pairwise_cons.mpr ⟨before, order⟩,
          by simp [nonempty]; exact ⟨key, later⟩⟩

-- Isolate the unique nonempty group for this held-out row. In particular,
-- no earlier or later group can contain another row with the held ID.
theorem fold_complement (fold : Nat → Nat) (rows : List Nat) (sorted : Sorted fold rows)
    (i : Nat) (inside : i ∈ rows) :
    ∃ left held right, runs fold rows = left ++ held :: right ∧
      held.key = fold i ∧ fold i ∉ left.map Run.key ∧
      held.rows = rows.filter (fun j => fold j == fold i) ∧
      left.flatMap Run.rows ++ right.flatMap Run.rows = rows.filter (fun j => fold j != fold i) := by
  obtain ⟨flat, order, constant⟩ := fold_runs fold rows sorted
  obtain ⟨held, mem, has⟩ := List.mem_flatMap.mp (flat.symm ▸ inside :
    i ∈ (runs fold rows).flatMap Run.rows)
  obtain ⟨left, right, split⟩ := List.append_of_mem mem
  have key := (constant held mem).2 i has
  have unique : ((runs fold rows).map Run.key).Nodup := order.imp Nat.ne_of_lt
  rw [split, List.map_append, List.map_cons] at unique
  obtain ⟨_, nd, disjoint⟩ := List.nodup_append.mp unique
  have absent : fold i ∉ left.map Run.key :=
    fun h => disjoint _ h _ List.mem_cons_self key
  have outside (j : Nat) (hj : j ∈ left.flatMap Run.rows ++ right.flatMap Run.rows) :
      fold j ≠ fold i := by
    rw [← List.flatMap_append] at hj
    obtain ⟨g, hg, hj⟩ := List.mem_flatMap.mp hj
    have original : g ∈ runs fold rows := by
      rw [split]
      rcases List.mem_append.mp hg with h | h <;> simp [h]
    rw [(constant g original).2 _ hj]
    intro eq
    rcases List.mem_append.mp hg with h | h
    · exact absent (eq ▸ List.mem_map_of_mem h)
    · exact (List.nodup_cons.mp nd).1 (by rw [← key, ← eq]; exact List.mem_map_of_mem h)
  have inGroup := fun j hj => ((constant held mem).2 j hj).trans key.symm
  refine ⟨left, held, right, split, key.symm, absent, ?_, ?_⟩
  all_goals
    rw [split, List.flatMap_append, List.flatMap_cons] at flat
    rw [← flat, List.filter_append, List.filter_append]
  · rw [List.filter_eq_nil_iff.mpr (by
          intro j hj; simpa using outside j (List.mem_append_left _ hj)),
        List.filter_eq_self.mpr (by simpa using inGroup),
        List.filter_eq_nil_iff.mpr (by
          intro j hj; simpa using outside j (List.mem_append_right _ hj))]
    simp
  · rw [List.filter_eq_self.mpr (by
          intro j hj; simpa using outside j (List.mem_append_left _ hj)),
        List.filter_eq_nil_iff.mpr (by simpa using inGroup),
        List.filter_eq_self.mpr (by
          intro j hj; simpa using outside j (List.mem_append_right _ hj))]
    simp

-- The reverse callback stores only group sizes. Recover its [start,end)
-- slice from the cursor, including the first and last groups.
theorem reverse_slice (left right : List Run) (held : Run) :
    let gs := left ++ held :: right
    let rows := gs.flatMap Run.rows
    let cursors := gs.scanr (fun g endPos => endPos - g.rows.length) rows.length
    ∃ stop, cursors[left.length+1]? = some stop ∧
      held.rows.length ≤ stop ∧ stop ≤ rows.length ∧
      (rows.drop (stop - held.rows.length)).take held.rows.length = held.rows := by
  have cursor (gs : List Run) (n : Nat) :
      gs.foldr (fun g pos => pos - g.rows.length) n = n - (gs.flatMap Run.rows).length := by
    induction gs with
    | nil => simp
    | cons b bs ih => simp [ih, Nat.sub_sub, Nat.add_comm]
  intro gs rows cursors
  have layout : rows =
      left.flatMap Run.rows ++ (held.rows ++ right.flatMap Run.rows) := by
    simp [rows, gs]
  refine ⟨(left.flatMap Run.rows).length + held.rows.length, ?_, by omega, ?_, ?_⟩
  · unfold cursors
    rw [List.getElem?_scanr, ite_eq_left (by simp [gs])]
    rw [show gs.drop (left.length+1) = right by
          rw [show gs = left ++ held :: right from rfl, List.drop_length_add_append]; rfl,
        cursor, layout]
    simp [← Nat.add_assoc]
  · rw [layout, List.length_append, List.length_append]
    omega
  · rw [Nat.add_sub_cancel, layout, List.drop_append_length, List.take_append_length]

-- Track the sample count exactly. The remaining state (mean, scatter)
-- has no algebraic laws: even the order of rounded merges is preserved.
structure Summary (S : Type) where
  n : Nat
  data : S

structure Reducer (Y S : Type) where
  empty : S
  summarize : List Y → S
  merge : Summary S → Summary S → S

variable {Y S V : Type} (r : Reducer Y S)

def zero : Summary S := ⟨0, r.empty⟩
def part (y : Nat → Y) (g : Run) : Summary S :=
  ⟨g.rows.length, r.summarize (g.rows.map y)⟩
def combine (a b : Summary S) : Summary S := ⟨a.n + b.n, r.merge a b⟩

-- Read one callback from aggregate. idxOf locates the scratch entry for
-- this fold, not an array index into a dense fold-by-category table.
-- The reverse scan at k+1 excludes k; using k would include held targets.
def callback (gs : List Run) (y : Nat → Y) (f : Nat) : Option (Summary S) := do
  let k := (gs.map Run.key).idxOf f
  let parts := gs.map (part r y)
  let before ← (parts.scanl (combine r) (zero r))[k]?
  let after ← (parts.scanr (combine r) (zero r))[k+1]?
  return combine r before after

theorem scratch_slot (left right : List Run) (held : Run) (absent : held.key ∉ left.map Run.key)
    (y : Nat → Y) :
    callback r (left ++ held :: right) y held.key =
      some (combine r ((left.map (part r y)).foldl (combine r) (zero r))
        ((right.map (part r y)).foldr (combine r) (zero r))) := by
  have pos : ((left ++ held :: right).map Run.key).idxOf held.key = left.length := by
    rw [List.map_append, List.idxOf_append]
    simp [absent]
  simp only [callback, pos, List.getElem?_scanl, List.getElem?_scanr, List.length_map,
    List.length_append, List.length_cons, ite_eq_left (Nat.le_add_right left.length (right.length+1)),
    ite_eq_left (by omega : left.length+1 < left.length + (right.length+1) + 1)]
  rw [← List.map_take, List.take_append_length, ← List.map_drop, List.drop_length_add_append]
  rfl

private theorem sample_counts (gs : List Run) (y : Nat → Y) (a : Summary S) :
    ((gs.map (part r y)).foldl (combine r) a).n = a.n + (gs.flatMap Run.rows).length ∧
    ((gs.map (part r y)).foldr (combine r) a).n = (gs.flatMap Run.rows).length + a.n := by
  induction gs generalizing a with
  | nil => simp
  | cons g gs ih =>
    simp only [List.map_cons, List.foldl_cons, List.foldr_cons, List.flatMap_cons,
      List.length_append, (ih _).1]
    constructor
    · exact Nat.add_assoc _ _ _
    · change g.rows.length + ((gs.map (part r y)).foldr (combine r) a).n = _
      rw [(ih a).2, Nat.add_assoc]

def training (fold : Nat → Nat) (i : Nat) (rows : List Nat) :=
  rows.filter fun j => fold j != fold i

-- Two executions may differ on every target in the held fold. The
-- full-data summary may change, but the two operands of this callback
-- are identical; in particular we never subtract from a full-data total.
theorem training_summary (fold : Nat → Nat) (i : Nat) (rows : List Nat)
    (ordered : Sorted fold rows) (inside : i ∈ rows) (y z : Nat → Y)
    (same : ∀ j ∈ rows, fold j ≠ fold i → y j = z j) :
    ∃ s, callback r (runs fold rows) y (fold i) = some s ∧
      callback r (runs fold rows) z (fold i) = some s ∧ s.n = (training fold i rows).length := by
  obtain ⟨left, held, right, split, key, absent, _, rest⟩ :=
    fold_complement fold rows ordered i inside
  have equal (gs : List Run) (sub : gs ⊆ left ++ right) :
      gs.map (part r y) = gs.map (part r z) := by
    apply List.map_congr_left
    intro g hg
    have values : g.rows.map y = g.rows.map z := by
      apply List.map_congr_left
      intro j hj
      have h : j ∈ (left ++ right).flatMap Run.rows := List.mem_flatMap_of_mem (sub hg) hj
      rw [List.flatMap_append, rest, List.mem_filter] at h
      exact same j h.1 (by simpa using h.2)
    simp [part, values]
  rw [← key] at absent
  rw [split, ← key, scratch_slot r _ _ _ absent, scratch_slot r _ _ _ absent,
    equal left (List.subset_append_left ..), equal right (List.subset_append_right ..)]
  refine ⟨_, rfl, rfl, ?_⟩
  change _ + _ = (training fold i rows).length
  rw [(sample_counts r left z _).1, (sample_counts r right z _).2, training, ← rest]
  simp [zero]

-- One feature and one output component. For classification fix the
-- sorted class vocabulary before forming y (a binary or one-vs-rest
-- target). Filtering by key preserves the within-category fold order.
def encode (fold key : Nat → Nat) (i : Nat) (rows : List Nat) (y : Nat → Y)
    (known : Bool) (mean : Summary S → V) (estimate : Summary S → Summary S → V) :
    Option V := do
  let prior ← callback r (runs fold rows) y (fold i)
  let category := rows.filter fun j => key j == key i
  let group ← callback r (runs fold category) y (fold i)
  return if known && group.n != 0 then estimate group prior else mean prior

-- This covers both fixed smoothing and the empirical-Bayes rule, where
-- prior and local *scatter* as well as both means enter the estimate.
theorem target_isolation (fold key : Nat → Nat) (i : Nat) (rows : List Nat)
    (ordered : Sorted fold rows) (inside : i ∈ rows) (y z : Nat → Y)
    (same : ∀ j ∈ rows, fold j ≠ fold i → y j = z j)
    (known : Bool) (mean : Summary S → V) (estimate : Summary S → Summary S → V) :
    ∃ value, encode r fold key i rows y known mean estimate = some value ∧
      encode r fold key i rows z known mean estimate = some value := by
  let category := rows.filter fun j => key j == key i
  obtain ⟨prior, py, pz, _⟩ := training_summary r fold i rows ordered inside y z same
  obtain ⟨group, gy, gz, _⟩ := training_summary r fold i category
    (List.Pairwise.filter _ ordered) (by simp [category, inside]) y z
    (fun j hj => same j (List.mem_filter.mp hj).1)
  unfold category at gy gz
  simp [encode, py, pz, gy, gz]

-- An explicitly unknown category can have training examples. A known
-- category seen only in this fold has none. Both fall back to the same
-- nonempty training prior, never to the inference map's global mean.
theorem training_prior (fold key : Nat → Nat) (i : Nat) (rows : List Nat)
    (ordered : Sorted fold rows) (inside : i ∈ rows) (other : ∃ j ∈ rows, fold j ≠ fold i)
    (y : Nat → Y) (known : Bool) (mean : Summary S → V) (estimate : Summary S → Summary S → V)
    (fallback : known = false ∨ ∀ j ∈ rows, key j = key i → fold j = fold i) :
    ∃ prior, callback r (runs fold rows) y (fold i) = some prior ∧ 0 < prior.n ∧
      encode r fold key i rows y known mean estimate = some (mean prior) := by
  let category := rows.filter fun j => key j == key i
  obtain ⟨prior, py, _, size⟩ := training_summary r fold i rows ordered inside y y
    (by intros; rfl)
  obtain ⟨group, gy, _, count⟩ := training_summary r fold i category
    (List.Pairwise.filter _ ordered) (by simp [category, inside]) y y (by intros; rfl)
  refine ⟨prior, py, ?_, ?_⟩
  · obtain ⟨j, hj, ne⟩ := other
    rw [size]
    exact List.length_pos_of_mem (a := j) (by simp [training, hj, ne])
  · have skip : known = false ∨ group.n = 0 := by
      refine fallback.imp_right fun absent => ?_
      rw [count, List.length_eq_zero_iff, training, List.filter_eq_nil_iff]
      intro j hj
      obtain ⟨mem, matchKey⟩ := List.mem_filter.mp hj
      simp [absent j mem (beq_iff_eq.mp matchKey)]
    unfold category at gy
    rcases skip with h | h <;> simp [encode, py, gy, h]

-- Discharge the row order and nonempty-complement assumptions for
-- automatically stratified targets. The allocation labels are fixed
-- separately from the response y of one binary or one-vs-rest column.
def rowOrder (n : Nat) (fold : Nat → Nat) :=
  (List.range n).mergeSort fun i j => decide (fold i < fold j ∨ (fold i = fold j ∧ i ≤ j))

theorem reduction_order (n : Nat) (fold : Nat → Nat) :
    (rowOrder n fold).Perm (List.range n) ∧ Sorted fold (rowOrder n fold) := by
  have order := List.pairwise_mergeSort
    (le := fun i j : Nat => decide (fold i < fold j ∨ (fold i = fold j ∧ i ≤ j)))
    (by simp; omega) (by simp; omega) (List.range n)
  exact ⟨List.mergeSort_perm .., order.imp (by simp; omega)⟩

theorem stratified_prior (s : Stratified.Shuffle) (n k i : Nat) (hk : 2 ≤ k) (fits : k ≤ n)
    (inside : i < n) (label key : Nat → Nat) (y : Nat → Y) (known : Bool)
    (mean : Summary S → V) (estimate : Summary S → Summary S → V)
    (fallback : known = false ∨ ∀ j < n, key j = key i →
      Stratified.ids s n k label j = Stratified.ids s n k label i) :
    let fold := Stratified.ids s n k label
    let rows := rowOrder n fold
    ∃ prior, callback r (runs fold rows) y (fold i) = some prior ∧
      prior.n = n - Baselines.foldQuota n k (fold i) ∧ 0 < prior.n ∧
      encode r fold key i rows y known mean estimate = some (mean prior) := by
  intro fold rows
  obtain ⟨perm, ordered⟩ := reduction_order n fold
  have mem := perm.mem_iff.mpr (List.mem_range.mpr inside)
  have valid := (Stratified.assigned_ids s n k label hk).1 i inside
  obtain ⟨_, size, _, pos⟩ := Stratified.fold_sizes s n k (fold i) label hk fits valid
  have count : (training fold i rows).length = n - Baselines.foldQuota n k (fold i) := by
    rw [training, (perm.filter _).length_eq]
    simpa [CrossFit.stratified] using size
  have other : ∃ j ∈ rows, fold j ≠ fold i := by
    have h : 0 < (training fold i rows).length := by rw [count, ← size]; exact pos
    simpa [training] using h
  obtain ⟨prior, atFold, nonempty, value⟩ := training_prior r fold key i rows ordered mem other
    y known mean estimate (fallback.imp_right
      (fun h j hj => h j (List.mem_range.mp (perm.mem_iff.mp hj))))
  obtain ⟨stats, atFold', _, length⟩ := training_summary r fold i rows ordered mem y y (by intros; rfl)
  have eq := Option.some.inj (atFold.symm.trans atFold')
  exact ⟨prior, atFold, eq ▸ length.trans count, nonempty, value⟩

-- The structural results above do not need exact arithmetic. For
-- comparison with independent refits, specialize to rational moments.
-- A mean m and scatter q represent sum = n*m, sumSquares = q + n*m*m.
def moments (xs : List Rat) : Summary (Rat × Rat) :=
  let m := xs.sum / xs.length
  ⟨xs.length, m, (xs.map (fun x => x*x)).sum - xs.sum * m⟩

def exactStats : Reducer Rat (Rat × Rat) where
  empty := (moments []).data
  summarize xs := (moments xs).data
  merge a b :=
    if a.n = 0 then b.data
    else if b.n = 0 then a.data
    else
      let fraction := (b.n : Rat) / (a.n + b.n : Rat)
      let delta := b.data.1 - a.data.1
      (a.data.1 + delta * fraction,
       a.data.2 + b.data.2 + delta * (delta * (a.n * fraction)))

-- Multiplying by the mass before the second factor of delta gives
-- the same two raw moments, even when the mass is below one.
private theorem pooled (a b x y q t : Rat) (h : 0 < a+b) :
    let r := b / (a+b)
    let z := x + (y-x)*r
    (a+b)*z = a*x+b*y ∧
    q+t+(y-x)*((y-x)*(a*r))+(a+b)*z*z = (q+a*x*x)+(t+b*y*y) := by
  intro r z
  have ratio : r * (a+b) = b := Rat.div_mul_cancel (Rat.ne_of_gt h)
  have claim : (a+b)*z = a*x + b*y := by unfold z; grind
  refine ⟨claim, ?_⟩
  rw [claim]
  unfold z
  grind

theorem merge_moments (xs ys : List Rat) :
    combine exactStats (moments xs) (moments ys) = moments (xs ++ ys) := by
  by_cases lx : xs = []
  · subst xs; simp [combine, exactStats, moments]
  by_cases ly : ys = []
  · subst ys; simp [combine, exactStats, moments, lx]
  have total : 0 < (xs.length : Rat) + ys.length := by
    rw [← Rat.natCast_add, Rat.natCast_pos]
    have := List.length_pos_iff.mpr lx
    omega
  have sum (vs : List Rat) (hne : vs ≠ []) :
      (vs.length : Rat) * (moments vs).data.1 = vs.sum := by
    rw [Rat.mul_comm]
    exact Rat.div_mul_cancel (by simpa using hne)
  obtain ⟨first, second⟩ := pooled xs.length ys.length (moments xs).data.1 (moments ys).data.1
    (moments xs).data.2 (moments ys).data.2 total
  let z := (moments xs).data.1 + ((moments ys).data.1 - (moments xs).data.1) *
    ((ys.length : Rat) / (xs.length + ys.length : Rat))
  have avg : z = (xs.sum + ys.sum) / ((xs.length : Rat) + ys.length) := by
    rw [← sum xs lx, ← sum ys ly, ← first, Rat.mul_comm _ z,
      Rat.mul_div_cancel (Rat.ne_of_gt total)]
  unfold z at avg
  rw [first, sum xs lx, sum ys ly, avg] at second
  simp [combine, exactStats, moments, lx, ly] at avg second ⊢
  grind

-- Within a run Rust uses the online centered update rather than
-- constructing and merging a singleton summary for every target.
def observe (a : Summary (Rat × Rat)) (x : Rat) :=
  let d := x - a.data.1
  let m := a.data.1 + d / (a.n + 1 : Rat)
  Summary.mk (a.n + 1) (m, a.data.2 + d*(x - m))

theorem run_moments (xs : List Rat) :
    xs.foldl observe (zero exactStats) = moments xs := by
  have add (vs : List Rat) (x : Rat) : observe (moments vs) x = moments (vs ++ [x]) := by
    have inv : (1 : Rat)⁻¹ = 1 := Rat.inv_eq_of_mul_eq_one (Rat.mul_one _)
    have one : moments [x] = ⟨1, x, 0⟩ := by
      simp [moments, Rat.div_def, inv, Rat.add_zero, Rat.sub_self]
    by_cases empty : vs = []
    · subst vs
      rw [List.nil_append, one]
      simp [observe, moments, Rat.div_def]
      grind
    rw [← merge_moments, one]
    have h : (vs.length + 1 : Rat) ≠ 0 := by
      have := Rat.natCast_pos.mpr (List.length_pos_iff.mpr empty)
      grind
    have ratio := Rat.mul_inv_cancel _ h
    simp [observe, combine, exactStats, moments, Rat.div_def, empty]
    grind
  suffices batch : ∀ vs, xs.foldl observe (moments vs) = moments (vs ++ xs) from batch []
  induction xs with
  | nil => simp
  | cons x xs ih =>
    intro vs
    rw [List.foldl_cons, add, ih, List.append_assoc, List.singleton_append]

private theorem scans (y : Nat → Rat) (gs : List Run) (init : List Rat) :
    ((gs.map (part exactStats y)).foldl (combine exactStats) (moments init) =
      moments (init ++ (gs.flatMap Run.rows).map y)) ∧
    ((gs.map (part exactStats y)).foldr (combine exactStats) (moments []) =
      moments ((gs.flatMap Run.rows).map y)) := by
  induction gs generalizing init with
  | nil => simp
  | cons g gs ih =>
    have piece : part exactStats y g = moments (g.rows.map y) := by
      simp [part, exactStats, moments]
    simp only [List.map_cons, List.foldl_cons, List.foldr_cons, piece, merge_moments,
      (ih _).1, (ih []).2, List.flatMap_cons, List.map_append, List.append_assoc, and_self]

-- Thus a reverse callback on either the full column or one category
-- has exactly the moments of that fold's training rows, in exact units.
theorem complement_refit (fold : Nat → Nat) (i : Nat) (rows : List Nat)
    (ordered : Sorted fold rows) (inside : i ∈ rows) (y : Nat → Rat) :
    callback exactStats (runs fold rows) y (fold i) =
      some (moments ((training fold i rows).map y)) := by
  obtain ⟨left, held, right, split, key, absent, _, rest⟩ :=
    fold_complement fold rows ordered i inside
  rw [← key] at absent
  rw [split, ← key, scratch_slot _ _ _ _ absent,
    show zero exactStats = moments [] from rfl, (scans y left []).1, (scans y right []).2,
    merge_moments, training, ← rest, List.map_append, List.nil_append]

-- A refit may instead visit the training rows in original order. Only
-- the exact model can rearrange the sums: target_isolation above keeps
-- a fixed computation order and makes no claim about refit rounding.
theorem perm_moments {xs ys : List Rat} (p : xs.Perm ys) : moments xs = moments ys := by
  have eq {a b : List Rat} (h : a.Perm b) : a.sum = b.sum := by
    induction h with
    | nil => rfl
    | cons x _ ih => simp [ih]
    | swap => simp only [List.sum_cons]; grind
    | trans _ _ ab bc => exact ab.trans bc
  rw [moments, moments, eq p, p.length_eq, eq (p.map _)]

-- `aggregate` returns the final forward accumulator for future queries.
-- It includes every part, unlike the summaries in the reverse callbacks.
def forward (fold : Nat → Nat) (order : List Nat) (y : Nat → Rat) :=
  let parts := (runs fold order).map fun g =>
    (g.rows.map y).foldl observe (zero exactStats)
  parts.foldl (combine exactStats) (zero exactStats)

theorem forward_refit {fold : Nat → Nat} {order rows : List Nat}
    (ordered : Sorted fold order) (perm : order.Perm rows) (y : Nat → Rat) :
    forward fold order y = moments (rows.map y) := by
  have partEq : (fun g : Run => (g.rows.map y).foldl observe (zero exactStats)) =
      part exactStats y := by
    funext g
    rw [run_moments]
    simp [part, exactStats, moments]
  rw [forward, partEq, show zero exactStats = moments [] from rfl,
    (scans y _ []).1, List.nil_append, (fold_runs fold order ordered).1, perm_moments (perm.map y)]

theorem encoding_refit (fold key : Nat → Nat) (n i : Nat) (rows : List Nat)
    (ordered : Sorted fold rows) (perm : rows.Perm (List.range n)) (inside : i < n)
    (y : Nat → Rat) (known : Bool)
    (estimate : Summary (Rat × Rat) → Summary (Rat × Rat) → Rat) :
    let train := (List.range n).filter fun j => fold j != fold i
    let group := train.filter fun j => key j == key i
    let prior := moments (train.map y)
    encode exactStats fold key i rows y known (fun s => s.data.1) estimate =
      some (if known && group.length != 0 then estimate (moments (group.map y)) prior
            else prior.data.1) := by
  intro train group prior
  have mem := perm.mem_iff.mpr (List.mem_range.mpr inside)
  let category := rows.filter fun j => key j == key i
  have all : (training fold i rows).Perm train := perm.filter _
  have matching : (training fold i category).Perm group := by
    have commute : training fold i category =
        (training fold i rows).filter (fun j => key j == key i) := by
      simp [training, category, Bool.and_comm]
    rw [commute]
    exact all.filter _
  have localStats := complement_refit fold i category (List.Pairwise.filter _ ordered)
    (by simp [category, mem]) y
  have priorStats := complement_refit fold i rows ordered mem y
  rw [perm_moments (all.map y)] at priorStats
  rw [perm_moments (matching.map y)] at localStats
  unfold category at localStats
  simp [encode, priorStats, localStats, prior, moments]

-- If an entire class is held out, its indicator is zero on training
-- rows. For binary targets the converse can leave all ones. Neither
-- case requires a new class dictionary or depends on the shrinkage.
theorem constant_training (fold key : Nat → Nat) (n i : Nat) (rows : List Nat)
    (ordered : Sorted fold rows) (perm : rows.Perm (List.range n)) (inside : i < n)
    (other : ∃ j < n, fold j ≠ fold i) (y : Nat → Rat) (known : Bool) (c : Rat)
    (constant : ∀ j < n, fold j ≠ fold i → y j = c)
    (weight : Summary (Rat × Rat) → Summary (Rat × Rat) → Rat) :
    let blend := fun group prior =>
      let w := weight group prior
      group.data.1 * w + prior.data.1 * (1-w)
    encode exactStats fold key i rows y known (fun s => s.data.1) blend = some c := by
  intro blend
  let train := (List.range n).filter fun j => fold j != fold i
  have total (vs : List Nat) (subset : vs ⊆ train) : (vs.map y).sum = c * vs.length := by
    induction vs with
    | nil => simp
    | cons j vs ih =>
      obtain ⟨mem, outside⟩ := List.mem_filter.mp (subset List.mem_cons_self)
      rw [List.map_cons, List.sum_cons, constant j (List.mem_range.mp mem) (by simpa using outside),
        ih (fun _ hk => subset (List.mem_cons_of_mem _ hk)), List.length_cons, Rat.natCast_add]
      grind
  have mean (vs : List Nat) (subset : vs ⊆ train) (nonempty : vs ≠ []) :
      (moments (vs.map y)).data.1 = c := by
    change (vs.map y).sum / (vs.map y).length = c
    rw [total _ subset, List.length_map]
    exact Rat.mul_div_cancel (by simpa using nonempty)
  obtain ⟨j, hj, ne⟩ := other
  have present : j ∈ train := by simp [train, hj, ne]
  have prior := mean train (fun _ h => h) (List.ne_nil_of_mem present)
  unfold train at prior
  rw [encoding_refit fold key n i rows ordered perm inside y known blend]
  let group := train.filter fun j => key j == key i
  by_cases empty : group = []
  · unfold group train at empty
    simp [empty, prior, -List.filter_filter]
  · have localMean := mean group List.filter_sublist.subset empty
    unfold group train at localMean
    have unchanged (w : Rat) : c*w + c*(1-w) = c := by grind
    simp [blend, prior, localMean, unchanged, -List.filter_filter]

-- This is the scatter used in the adaptive weight. Its zero branch
-- corresponds exactly to a constant training column, including a
-- one-vs-rest indicator for a class missing from the training rows.
theorem training_scatter (xs : List Rat) :
    let m := (moments xs).data.1
    let q := (moments xs).data.2
    0 ≤ q ∧ (q = 0 ↔ ∀ x ∈ xs, x = m) := by
  intro m q
  have sum : (xs.length : Rat) * m = xs.sum := by
    by_cases h : xs = []
    · subst xs; simp
    rw [Rat.mul_comm]
    exact Rat.div_mul_cancel (by simpa using h)
  let d := fun x => (x-m)*(x-m)
  have aux (vs : List Rat) : (vs.map d).sum =
      (vs.map (fun x => x*x)).sum - 2*vs.sum*m + vs.length*m*m := by
    induction vs with
    | nil => simp; grind
    | cons x vs ih =>
      rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons, List.sum_cons,
        List.length_cons, Rat.natCast_add]
      unfold d
      grind
  have same : (xs.map d).sum = q := by
    rw [aux, sum]
    change _ = (xs.map (fun x => x*x)).sum - xs.sum * m
    clear aux
    grind
  rw [← same]
  clear aux same sum
  have check (vs : List Rat) : 0 ≤ (vs.map d).sum ∧
      ((vs.map d).sum = 0 ↔ ∀ x ∈ vs, x = m) := by
    induction vs with
    | nil => simp
    | cons x vs ih =>
      have pos : 0 ≤ d x := by
        by_cases h : 0 ≤ x-m
        · exact Rat.mul_nonneg h h
        · have neg : 0 ≤ -(x-m) := by grind
          have := Rat.mul_nonneg neg neg
          unfold d; grind
      have zero : d x = 0 ↔ x = m := by
        unfold d
        rw [Rat.mul_eq_zero]
        grind
      rw [List.map_cons, List.sum_cons, List.forall_mem_cons, ← zero, ← ih.2]
      exact ⟨Rat.add_nonneg pos ih.1, by grind⟩
  exact check xs

-- When variance would underflow, normalize by the training scatter
-- before dividing by either count. Both expressions have the same
-- weight in (0,1], with full local weight exactly for zero local scatter.
theorem adaptive_weight (n total scatter withinClass : Rat)
    (hn : 0 < n) (ht : 0 < total) (hp : 0 < scatter) (hc : 0 ≤ withinClass) :
    let v := scatter / total
    let weight := v / (v + withinClass / n / n)
    weight = 1 / (1 + withinClass / scatter * total / n / n) ∧
    0 < weight ∧ weight ≤ 1 ∧ (weight = 1 ↔ withinClass = 0) := by
  intro v weight
  have pos : 0 < v := Rat.mul_pos hp (Rat.inv_pos.mpr ht)
  have inv := Rat.le_of_lt (Rat.inv_pos.mpr hn)
  have nonneg : 0 ≤ withinClass / n / n := Rat.mul_nonneg (Rat.mul_nonneg hc inv) inv
  have valid : 0 < v + withinClass / n / n := by grind
  have factor : v * (1 + withinClass / scatter * total / n / n) = v + withinClass / n / n := by
    have a := Rat.div_mul_cancel (a := scatter) (Rat.ne_of_gt ht)
    have b := Rat.div_mul_cancel (a := withinClass) (Rat.ne_of_gt hp)
    unfold v
    simp only [Rat.div_def] at *
    grind
  have same : weight = 1 / (1 + withinClass / scatter * total / n / n) := by
    unfold weight
    rw [← factor, Rat.div_def v, Rat.inv_mul_rev, Rat.div_def 1, Rat.one_mul,
      Rat.mul_comm v, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt pos), Rat.mul_one]
  have clear : weight * (v + withinClass / n / n) = v := Rat.div_mul_cancel (Rat.ne_of_gt valid)
  refine ⟨same, Rat.mul_pos pos (Rat.inv_pos.mpr valid), ?_, ?_⟩
  · apply Rat.not_lt.mp
    intro h
    have := Rat.mul_lt_mul_of_pos_right h valid
    grind
  · have first := Rat.div_mul_cancel (a := withinClass / n) (Rat.ne_of_gt hn)
    have second := Rat.div_mul_cancel (a := withinClass) (Rat.ne_of_gt hn)
    constructor
    · intro eq; grind
    · intro eq
      rw [same, eq]
      simp [Rat.div_def]
      exact Rat.inv_eq_of_mul_eq_one (by grind)

end TargetEncoding
