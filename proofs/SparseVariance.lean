import Sparse

namespace SparseVariance

variable {A S : Type}
abbrev Row (A : Type) := List (Nat × A)
abbrev Ordered (row : Row A) := row.Pairwise (fun a b => a.1 < b.1)

def column (rows : List (Row A)) (j : Nat) := rows.map (List.lookup j)
def stored (c : List (Option A)) := c.filterMap id

-- Each pass visits a single stream of entries. Row offsets matter for
-- the total row count but are not consulted during these updates.
def update (step : Nat → S → A → S) (state : Nat → S) (e : Nat × A) (j : Nat) :=
  if e.1 = j then step j (state j) e.2 else state j

private theorem one_row (row : Row A) (sorted : Ordered row) (j : Nat) :
    (row.filter (fun e => e.1 == j)).map Prod.snd = (row.lookup j).toList := by
  induction row with
  | nil => rfl
  | cons e row ih =>
    obtain ⟨k,v⟩ := e
    obtain ⟨lt, rest⟩ := List.pairwise_cons.mp sorted
    by_cases h : j = k
    · subst k
      have tail : row.filter (fun e => e.1 == j) = [] := by
        apply List.filter_eq_nil_iff.mpr
        intro e he
        exact fun eq => Nat.ne_of_lt (lt _ he) (beq_iff_eq.mp eq).symm
      simp [tail]
    · have miss : (j == k) = false := by simpa
      simp [List.lookup_cons, miss, Ne.symm h, ih rest]

theorem stored_column (rows : List (Row A)) (sorted : ∀ r ∈ rows, Ordered r) (j : Nat) :
    (rows.flatten.filter (fun e => e.1 == j)).map Prod.snd = stored (column rows j) := by
  induction rows with
  | nil => rfl
  | cons r rows ih =>
    obtain ⟨first,rest⟩ := List.forall_mem_cons.mp sorted
    rw [List.flatten_cons, List.filter_append, List.map_append, one_row r first, ih rest]
    unfold stored column
    cases h : r.lookup j <;> simp [h]

-- For both passes, boundaries between blocks may move. Neither the
-- stored values nor the order of *rounded* per-feature updates changes.
theorem column_scan (blocks : List (List (Row A)))
    (sorted : ∀ r ∈ blocks.flatten, Ordered r)
    (step : Nat → S → A → S) (init : Nat → S) (j : Nat) :
    (blocks.foldl (fun st rows => rows.flatten.foldl (update step) st) init) j =
      (stored (column blocks.flatten j)).foldl (step j) (init j) := by
  have group := Streaming.ordered_row_groups (blocks.map List.flatten) init (update step)
  rw [List.foldl_map, ← List.flatten_flatten] at group
  rw [group, ← stored_column _ sorted, List.foldl_map, List.foldl_filter]
  clear group
  generalize blocks.flatten.flatten = entries
  induction entries generalizing init with
  | nil => rfl
  | cons e es ih =>
    rw [List.foldl_cons, List.foldl_cons, ih]
    simp [update]

-- Outer none: no CSR entry, hence a measured zero. Inner none: a
-- stored NaN. An explicit numeric zero has both constructors present.
abbrev Column := List (Option (Option Int))
def observed (c : Column) := c.filterMap fun slot => slot.getD (some 0)
def seen (c : Column) := (stored c).filterMap id
def count (c : Column) := c.length - (stored c).countP Option.isNone
def zeros (c : Column) := c.length - (stored c).length

-- Putting the implicit zeros last is justified for exact commutative
-- sums, not for arbitrary rounded folds.
theorem observed_entries (c : Column) :
    (observed c).Perm (seen c ++ List.replicate (zeros c) 0) := by
  induction c with
  | nil => exact .nil
  | cons slot c ih =>
    have valid : (stored c).length ≤ c.length := List.length_filterMap_le _ _
    cases slot with
    | none =>
      have more : zeros (none :: c) = zeros c + 1 := by
        simp only [zeros, stored, List.length_cons, List.filterMap_cons_none (by rfl : id none = none)]
        unfold stored at valid
        omega
      rw [more, List.replicate_succ]
      exact (ih.cons 0).trans List.perm_middle.symm
    | some x =>
      have same : zeros (some x :: c) = zeros c := by simp [zeros, stored]
      rw [same]
      cases x with
      | none => exact ih
      | some v => exact ih.cons v

theorem observation_counts (c : Column) :
    count c = (observed c).length ∧ count c - (seen c).length = zeros c := by
  have parts : count c = (seen c).length + zeros c :=
    (Streaming.sparse_observation_count (stored c) c.length (List.length_filterMap_le _ _)).1
  have total := (observed_entries c).length_eq
  rw [List.length_append, List.length_replicate] at total
  omega

def energy (xs : List Int) :=
  (xs.length : Int) * (xs.map (fun x => x*x)).sum - xs.sum * xs.sum

-- n² times the population variance. The stored NaN's residual is zero
-- regardless of the center; an absent entry's residual is minus the center.
def corrected (c : Column) (m : Int) :=
  let z := ((count c - (seen c).length : Nat) : Int)
  let d := (stored c).map fun v => v.getD m - m
  let residual := d.sum - z*m
  let squares := (d.map fun v => v*v).sum + z*m*m
  (count c : Int)*squares - residual*residual

private theorem sum_perm {xs ys : List Int} (p : xs.Perm ys) : xs.sum = ys.sum := by
  rw [List.sum_eq_foldl, List.sum_eq_foldl]
  exact p.foldl_eq' (by intros; omega) _

theorem observed_energy (c : Column) (m : Int) : corrected c m = energy (observed c) := by
  have residual (xs : List (Option Int)) :
      (xs.map (fun v => v.getD m - m)).sum =
        ((xs.filterMap id).map (fun x => x-m)).sum := by
    induction xs with
    | nil => rfl
    | cons x xs ih => cases x <;> simp [ih]
  have squares := (Streaming.observed_scatter (stored c) m).2.2
  have perm := observed_entries c
  have length : count c = (seen c).length + zeros c := by
    rw [(observation_counts c).1, perm.length_eq, List.length_append, List.length_replicate]
  unfold corrected energy
  simp only [List.map_map, Function.comp_def, residual, squares, (observation_counts c).2]
  rw [sum_perm perm, sum_perm (perm.map (fun x => x*x)), perm.length_eq]
  simp only [List.map_append, List.map_replicate, List.sum_append, List.sum_replicate_int,
    List.length_append, List.length_replicate, length, Int.natCast_add, Int.mul_zero, Int.add_zero]
  exact Streaming.sparse_corrected_scatter (seen c) (zeros c) m

def Varies (xs : List Int) := ∃ a ∈ xs, ∃ b ∈ xs, a ≠ b

-- The update from adding x to a column is the sum of squared gaps
-- between x and every earlier observation. No division or exact mean.
theorem energy_step (x : Int) (xs : List Int) :
    energy (x :: xs) = energy xs + (xs.map (fun y => (y-x)*(y-x))).sum := by
  unfold energy
  rw [← Streaming.corrected_scatter _ x, ← Streaming.corrected_scatter xs x]
  simp only [List.map_map, Function.comp_def, List.map_cons, List.sum_cons,
    List.length_cons, Int.natCast_add, Int.natCast_one]
  grind

private theorem gaps (x : Int) (xs : List Int) :
    let s := (xs.map (fun y => (y-x)*(y-x))).sum
    0 ≤ s ∧ (s = 0 ↔ ∀ y ∈ xs, y = x) := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    have pos : 0 ≤ (y-x)*(y-x) := by
      by_cases h : 0 ≤ y-x
      · exact Int.mul_nonneg h h
      · have neg : 0 ≤ -(y-x) := by omega
        simpa only [Int.neg_mul_neg] using Int.mul_nonneg neg neg
    have zero := Int.mul_eq_zero (a := y-x) (b := y-x)
    simp only [List.map_cons, List.sum_cons, List.forall_mem_cons, ← ih.2]
    have := ih.1
    omega

theorem energy_positive (xs : List Int) : 0 ≤ energy xs ∧ (0 < energy xs ↔ Varies xs) := by
  induction xs with
  | nil => simp [energy, Varies]
  | cons x xs ih =>
    have uniform : ¬Varies (x :: xs) ↔ ∀ y ∈ xs, y = x := by
      constructor
      · intro h y hy
        exact Classical.byContradiction fun ne =>
          h ⟨y, List.mem_cons_of_mem x hy, x, List.mem_cons_self, ne⟩
      · rintro all ⟨a,ha,b,hb,diff⟩
        have eq : ∀ y ∈ x :: xs, y = x := List.forall_mem_cons.mpr ⟨rfl,all⟩
        exact diff ((eq _ ha).trans (eq _ hb).symm)
    obtain ⟨pos,zero⟩ := gaps x xs
    rw [energy_step]
    refine ⟨Int.add_nonneg ih.1 pos, ?_⟩
    by_cases same : ∀ y ∈ xs, y = x
    · have none : ¬Varies xs := by
        rintro ⟨a,ha,b,hb,diff⟩
        exact diff ((same _ ha).trans (same _ hb).symm)
      rw [zero.mpr same, Int.add_zero, ih.2]
      exact iff_of_false none (uniform.mpr same)
    · have ne := mt zero.mp same
      exact iff_of_true (by have := ih.1; omega) (Classical.byContradiction (mt uniform.mp same))

-- One extra zero suffices for the extrema, even across many empty
-- rows. Unlike the variance divisor, the cap needs a complete column.
def extrema (c : Column) := if zeros c = 0 then seen c else 0 :: seen c
def spread (c : Column) := (extrema c).max?.getD 0 - (extrema c).min?.getD 0

theorem extrema_members (c : Column) (x : Int) : x ∈ extrema c ↔ x ∈ observed c := by
  rw [(observed_entries c).mem_iff, List.mem_append, List.mem_replicate]
  unfold extrema
  split <;> simp_all [or_comm]

theorem range_test (c : Column) (v : Int) :
    0 < min v (spread c) ↔ 0 < v ∧ Varies (observed c) := by
  have same : Varies (observed c) ↔ Varies (extrema c) := by
    simp only [Varies, extrema_members]
  rw [same, spread]
  by_cases empty : extrema c = []
  · simp [empty, Varies]; omega
  rw [List.max?_eq_some_max empty, List.min?_eq_some_min empty]
  exact Streaming.variance_zero_support _ _ _ _ (List.min_mem empty) (List.max_mem empty)
    (fun _ mem => ⟨List.min_le_of_mem mem, List.le_max_of_mem mem⟩)

-- Given a *measured* variance v and cutoff t in common units, allow
-- roundoff and underflow to affect v. An empty column reports no score.
def report (c : Column) (t v : Int) : Option Int :=
  if count c = 0 then none
  else if t = 0 ∧ count c = c.length then some (min v (spread c)) else some v

def passes (c : Column) (t v : Int) := (report c t v).any fun x => decide (t < x)

theorem measured_test (c : Column) (t v : Int) :
    passes c t v ↔ observed c ≠ [] ∧ t < v ∧
      (t = 0 → count c = c.length → Varies (observed c)) := by
  have empty : count c = 0 ↔ observed c = [] := by simp [(observation_counts c).1]
  unfold passes report
  split
  next h => simp [empty.mp h]
  next h =>
    have some := mt empty.mpr h
    split
    next cap => simp [cap.1, cap.2, some, range_test]
    next uncapped => simp only [Option.any_some, decide_eq_true_eq]; grind

-- Compare against p/q by clearing q*n². At cutoff zero only the sign
-- of the range matters. This is a decision, not a scaled, capped score.
def exactTest (c : Column) (m : Int) (p q : Nat) :=
  passes c (p * count c * count c : Nat) ((q : Int) * corrected c m)

theorem exact_test (c : Column) (m : Int) (p q : Nat) :
    exactTest c m p q ↔
      ((p * (observed c).length * (observed c).length : Nat) : Int) <
        (q : Int) * energy (observed c) := by
  rw [exactTest, measured_test, observed_energy, (observation_counts c).1]
  refine ⟨fun h => h.2.1, fun lt => ⟨?_, lt, ?_⟩⟩
  · intro empty
    simp [empty, energy] at lt
  · intro zero _
    obtain ⟨pos,varies⟩ := energy_positive (observed c)
    apply varies.mp
    by_cases h : energy (observed c) = 0
    · rw [zero, h, Int.mul_zero] at lt
      omega
    · omega

theorem zero_test (c : Column) (m : Int) :
    exactTest c m 0 1 ↔ Varies (observed c) := by
  simp [exact_test, (energy_positive (observed c)).2]

-- Storing an implicit zero or removing an explicit one may change
-- rounding. In the exact model it cannot change even a tied decision.
theorem store_zero (left right : Column) (m m' : Int) (p q : Nat) :
    exactTest (left ++ none :: right) m p q =
      exactTest (left ++ some (some 0) :: right) m' p q := by
  apply Bool.eq_iff_iff.mpr
  simp only [exact_test, observed, List.filterMap_append]
  rfl

-- The overflow retry computes in smaller units. Express the original
-- readings as k times those smaller integers, preserving both kinds of
-- absence. This assumes the unit conversion itself is exact.
def original (c : Column) (k : Int) : Column := c.map (Option.map (Option.map (k * ·)))

theorem observed_units (c : Column) (k : Int) :
    observed (original c k) = (observed c).map (k * ·) ∧ count (original c k) = count c := by
  have same : observed (original c k) = (observed c).map (k * ·) := by
    rw [observed, original, List.filterMap_map, observed, List.map_filterMap]
    congr 1
    funext slot
    cases slot <;> simp
  exact ⟨same, by rw [(observation_counts _).1, same, List.length_map, (observation_counts c).1]⟩

theorem quadratic_units (c : Column) (k m m' : Int) :
    corrected (original c k) m' = k*k*corrected c m := by
  rw [observed_energy, observed_energy, (observed_units c k).1]
  have sums (xs : List Int) :
      (xs.map (k * ·)).sum = k*xs.sum ∧
      (xs.map (fun v => k*v*(k*v))).sum = k*k*(xs.map (fun v => v*v)).sum := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, ih.1, ih.2]
      grind
  simp only [energy, List.length_map, List.map_map, Function.comp_def,
    (sums _).1, (sums _).2]
  grind

theorem range_units (c : Column) (k : Int) (positive : 0 < k) :
    spread (original c k) = k * spread c := by
  have members (x : Int) :
      x ∈ extrema (original c k) ↔ ∃ y ∈ extrema c, k*y = x := by
    simp only [extrema_members, (observed_units c k).1, List.mem_map]
  unfold spread
  by_cases empty : extrema c = []
  · have none : extrema (original c k) = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      simp [members, empty]
    simp [none, empty]
  have hi : (extrema (original c k)).max? = some (k * (extrema c).max empty) := by
    refine List.max?_eq_some_iff.mpr ⟨(members _).mpr ⟨_, List.max_mem empty, rfl⟩, ?_⟩
    intro x hx
    obtain ⟨y,hy,rfl⟩ := (members _).mp hx
    exact (Int.mul_le_mul_left positive).mpr (List.le_max_of_mem hy)
  have lo : (extrema (original c k)).min? = some (k * (extrema c).min empty) := by
    refine List.min?_eq_some_iff.mpr ⟨(members _).mpr ⟨_, List.min_mem empty, rfl⟩, ?_⟩
    intro x hx
    obtain ⟨y,hy,rfl⟩ := (members _).mp hx
    exact (Int.mul_le_mul_left positive).mpr (List.min_le_of_mem hy)
  rw [hi, lo, List.max?_eq_some_max empty, List.min?_eq_some_min empty, Int.mul_sub]
  rfl

-- Nonempty columns only. Clear n² on both sides of the minimum.
-- A precomputed range in original units must not be scaled a second time.
def numerator (c : Column) (cap : Bool) (m : Int) :=
  if cap ∧ count c = c.length then min (corrected c m) (spread c * count c * count c)
  else corrected c m

theorem retry_value (c : Column) (k m m' : Int) (positive : 0 < k) (cap : Bool) :
    numerator (original c k) cap m' =
      if cap ∧ count c = c.length then min (k*k*corrected c m) (k*spread c * count c * count c)
      else k*k*corrected c m := by
  rw [numerator, quadratic_units c k m m', range_units c k positive, (observed_units c k).2]
  simp [original]

-- Even when the uncapped variance exceeds the output limit, a complete
-- column at cutoff zero has a usable score iff the range itself fits.
theorem capped_overflow (c : Column) (m limit : Int) (cap : Bool) (nonempty : 0 < count c)
    (large : limit * count c * count c < corrected c m) :
    numerator c cap m ≤ limit * count c * count c ↔
      cap ∧ count c = c.length ∧ spread c ≤ limit := by
  have pos : 0 < (count c : Int) := by omega
  have fits : spread c * count c * count c ≤ limit * count c * count c ↔ spread c ≤ limit := by
    rw [Int.mul_le_mul_right pos, Int.mul_le_mul_right pos]
  unfold numerator
  split <;> grind

end SparseVariance
