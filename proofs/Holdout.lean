import Stratified

namespace Holdout

open Selection Stratified

-- The class vocabulary may include unused labels. The split is made on
-- observed groups in encoded order, retaining the original order within each.
def observed (n k : Nat) (label : Nat → Nat) :=
  (List.range k).filter (fun j => !(groupRows n label j).isEmpty)

theorem observed_groups (n k : Nat) (label : Nat → Nat) (valid : ∀ i < n, label i < k) :
    let keys := observed n k label
    keys.Nodup ∧ (∀ j, j ∈ keys ↔ ∃ i < n, label i = j) ∧
      (keys.flatMap (groupRows n label)).Perm (List.range n) := by
  intro keys
  have unique : keys.Nodup := List.nodup_range.filter _
  have membership (j : Nat) : j ∈ keys ↔ ∃ i < n, label i = j := by
    simp only [keys, observed, List.mem_filter, List.mem_range, Bool.not_eq_true',
      List.isEmpty_eq_false_iff]
    rw [← List.length_pos_iff, groupRows, ← List.countP_eq_length_filter, List.countP_pos_iff]
    simp only [List.mem_range, beq_iff_eq]
    exact ⟨And.right, fun ⟨i, hi, e⟩ => ⟨e ▸ valid i hi, i, hi, e⟩⟩
  have order : keys.Perm ((List.range n).map label).eraseDups := by
    apply (List.perm_ext_iff_of_nodup unique (distinct_keys _)).mpr
    simp [membership, List.mem_eraseDups]
  refine ⟨unique, membership, ?_⟩
  rw [List.flatMap_def]
  exact (order.map _).flatten.trans (class_partition n label).1

-- Each bucket contains equal computed fractional parts. Incoming order
-- across buckets is descending; the within-bucket draws are arbitrary.
def ranked (rank : Nat → Nat) (xs : List Nat) :=
  xs.Pairwise (fun i j => rank j ≤ rank i)

def visits (s : Shuffle) (buckets : List (List Nat)) :=
  buckets.flatMap (fun b => s.apply b b)

theorem shuffled_ties (s : Shuffle) (rank : Nat → Nat) (buckets : List (List Nat))
    (ties : ∀ b ∈ buckets, ∀ i ∈ b, ∀ j ∈ b, rank i = rank j)
    (sorted : ranked rank buckets.flatten) :
    (visits s buckets).Perm buckets.flatten ∧ ranked rank (visits s buckets) := by
  induction buckets with
  | nil => exact ⟨.rfl, .nil⟩
  | cons b bs ih =>
    rw [ranked, List.flatten_cons, List.pairwise_append] at sorted
    obtain ⟨perm, tail⟩ := ih (fun a ha => ties a (by simp [ha])) sorted.2.1
    have head := s.perm b b
    rw [visits, List.flatMap_cons, List.flatten_cons]
    refine ⟨head.append perm, List.pairwise_append.mpr ⟨?_, tail, ?_⟩⟩
    · apply List.pairwise_iff_getElem.mpr
      intro i j hi hj _
      exact Nat.le_of_eq (ties b (by simp) _ (head.mem_iff.mp (List.getElem_mem hj))
        _ (head.mem_iff.mp (List.getElem_mem hi)))
    · exact fun i hi j hj => sorted.2.2 i (head.mem_iff.mp hi) j (perm.mem_iff.mp hj)

-- The loop stops as soon as the last extra row is awarded. Any unused
-- permutations in `visits` are immaterial; no RNG draws for them are required.
def awards (s : Shuffle) : List (List Nat) → Nat → List Nat
  | [], _ => []
  | b :: bs, left =>
    let ids := (s.apply b b).take left
    ids ++ (if left = ids.length then [] else awards s bs (left - ids.length))

theorem award_prefix (s : Shuffle) (buckets : List (List Nat)) (left : Nat) :
    awards s buckets left = (visits s buckets).take left := by
  induction buckets generalizing left with
  | nil => simp [awards, visits]
  | cons b bs ih =>
    rw [awards, visits, List.flatMap_cons, List.take_append]
    simp only [List.length_take]
    split
    · rw [show left - (s.apply b b).length = 0 by omega, List.take_zero]
    · rw [ih, show left - min left (s.apply b b).length = left - (s.apply b b).length by omega]
      rfl

def total (keys : List Nat) (f : Nat → Nat) := (keys.map f).sum

def quota (keys : List Nat) (draws : Nat) (base : Nat → Nat) (order : List Nat) (i : Nat) :=
  base i + if i ∈ order.take (draws - total keys base) then 1 else 0

private theorem increment_sum (base : Nat → Nat) (wins rest : List Nat)
    (unique : (wins ++ rest).Nodup) :
    total (wins ++ rest) (fun i => base i + if i ∈ wins then 1 else 0) =
      total (wins ++ rest) base + wins.length := by
  have first (xs : List Nat) : total xs (fun i => base i + 1) = total xs base + xs.length := by
    induction xs with
    | nil => simp [total]
    | cons i is ih =>
      simp only [total, List.map_cons, List.sum_cons, List.length_cons] at ih ⊢
      omega
  have absent (i : Nat) (hi : i ∈ rest) : i ∉ wins :=
    fun h => (List.nodup_append.mp unique).2.2 i h i hi rfl
  simp only [total, List.map_append, List.sum_append] at first ⊢
  rw [List.map_congr_left (l := wins) (g := fun i => base i + 1) (fun i hi => by simp [hi]),
      List.map_congr_left (l := rest) (g := base) (fun i hi => by simp [absent i hi]), first]
  omega

-- A floor and priority supplied by the implementation need not be the
-- exact mathematical share. The cutoff separates enough non-full classes
-- from the others; for exact remainders it is simply zero.
structure Budget (keys : List Nat) (draws : Nat) (cap base rank : Nat → Nat)
    (cut : Nat) : Prop where
  floors : total keys base ≤ draws
  enough : draws - total keys base ≤ keys.countP (fun i => decide (cut < rank i))
  bounds : ∀ i ∈ keys, base i ≤ cap i ∧ (cut < rank i → base i < cap i)

theorem quota_bounds (keys order : List Nat) (draws cut : Nat) (cap base rank : Nat → Nat)
    (unique : keys.Nodup) (perm : order.Perm keys) (sorted : ranked rank order)
    (safe : Budget keys draws cap base rank cut) :
    let q := quota keys draws base order
    total keys q = draws ∧
      (∀ i ∈ keys, q i ≤ cap i ∧ base i ≤ q i ∧ q i ≤ base i + 1 ∧
        (base i < q i → cut < rank i)) ∧
      ∀ i ∈ keys, ∀ j ∈ keys, base i < q i → q j = base j → rank j ≤ rank i := by
  let left := draws - total keys base
  let wins := order.take left
  let rest := order.drop left
  let eligible := fun i => decide (cut < rank i)
  have parts : wins ++ rest = order := List.take_append_drop _ _
  have allKeys : (wins ++ rest).Perm keys := by rw [parts]; exact perm
  have enough : left ≤ (wins ++ rest).countP eligible := by
    rw [allKeys.countP_eq]
    exact safe.enough
  have size : wins.length = left := by
    rw [parts] at enough
    exact (List.length_take).trans (Nat.min_eq_left (Nat.le_trans enough List.countP_le_length))
  have above := (List.pairwise_append.mp (show ranked rank (wins ++ rest) by
    rw [parts]; exact sorted)).2.2
  have high (i : Nat) (hi : i ∈ wins) : cut < rank i := by
    apply Classical.byContradiction
    intro low
    have zero : rest.countP eligible = 0 := by
      apply List.countP_eq_zero.mpr
      intro j hj
      exact fun h => low (Nat.lt_of_lt_of_le (of_decide_eq_true h) (above i hi j hj))
    rw [List.countP_append, zero, Nat.add_zero] at enough
    have full : wins.countP eligible = wins.length := by
      exact Nat.le_antisymm List.countP_le_length (by rw [size]; exact enough)
    exact low (of_decide_eq_true (List.countP_eq_length.mp full i hi))
  intro q
  refine ⟨?_, ?_, ?_⟩
  · have h := increment_sum base wins rest (allKeys.symm.nodup unique)
    change total (wins ++ rest) q = _ at h
    unfold total at h
    rw [(allKeys.map q).sum_nat, (allKeys.map base).sum_nat, size] at h
    exact h.trans (Nat.add_sub_of_le safe.floors)
  · intro i hi
    obtain ⟨le, lt⟩ := safe.bounds i hi
    change let z := base i + if i ∈ wins then 1 else 0
           z ≤ cap i ∧ base i ≤ z ∧ z ≤ base i + 1 ∧ (base i < z → cut < rank i)
    by_cases hit : i ∈ wins
    · have := high i hit
      simp only [hit, ↓reduceIte]
      omega
    · simp [hit, le]
  · intro i _ j hj more same
    have chosen : i ∈ wins := by
      change base i < base i + (if i ∈ wins then 1 else 0) at more
      split at more <;> first | assumption | omega
    have missed : j ∉ wins := by
      intro h
      change base j + (if j ∈ wins then 1 else 0) = base j at same
      simp [h] at same
    exact above i chosen j ((List.mem_append.mp (allKeys.mem_iff.mpr hj)).resolve_left missed)

-- First pass: a class of size c has exact share c * draws / n. If its
-- computed share differs by less than c / n, summing the errors loses
-- less than one row. This still permits a floor to change at an integer.
-- `scale * base + rank` encodes the computed share in common fixed-point
-- units, so these two strict inequalities are checkable without floats.
theorem rounded_budget (keys : List Nat) (n draws scale : Nat) (cap base rank : Nat → Nat)
    (population : total keys cap = n) (strict : draws < n)
    (close : ∀ i ∈ keys, rank i < scale ∧
      n * (scale * base i + rank i) < scale * (cap i * (draws + 1)) ∧
      scale * (cap i * draws) < n * (scale * base i + rank i) + scale * cap i) :
    Budget keys draws cap base rank 0 := by
  have bracket (i : Nat) (hi : i ∈ keys) :
      n * base i < cap i * (draws + 1) ∧
      cap i * draws < n * base i + n * (if 0 < rank i then 1 else 0) + cap i := by
    obtain ⟨rem, up, down⟩ := close i hi
    have lo : scale * (n * base i) ≤ n * (scale * base i + rank i) := by
      rw [Nat.mul_left_comm scale n]
      exact Nat.mul_le_mul_left _ (by omega)
    have hi : n * (scale * base i + rank i) ≤
        scale * (n * (base i + if 0 < rank i then 1 else 0)) := by
      rw [Nat.mul_left_comm scale n]
      apply Nat.mul_le_mul_left
      rw [Nat.mul_add]
      split <;> simp only [Nat.mul_one, Nat.mul_zero] <;> omega
    refine ⟨Nat.lt_of_mul_lt_mul_left (Nat.lt_of_le_of_lt lo up), ?_⟩
    rw [← Nat.mul_add]
    exact Nat.lt_of_mul_lt_mul_left (show scale * (cap i * draws) <
        scale * (n * (base i + if 0 < rank i then 1 else 0) + cap i) by
      rw [Nat.mul_add scale]
      omega)
  have aggregate (xs : List Nat) (sub : xs ⊆ keys) (nonempty : xs ≠ []) :
      n * total xs base < total xs cap * (draws + 1) ∧
      total xs cap * draws < n * total xs base +
        n * xs.countP (fun i => decide (0 < rank i)) + total xs cap := by
    induction xs with
    | nil => contradiction
    | cons i is ih =>
      have one := bracket i (sub (by simp))
      by_cases empty : is = []
      · simpa [empty, total] using one
      have tail := ih (fun _ h => sub (List.mem_cons_of_mem _ h)) empty
      simp only [total, List.map_cons, List.sum_cons, List.countP_cons, decide_eq_true_eq,
        Nat.add_mul, Nat.mul_add] at one tail ⊢
      omega
  have positive : 0 < n := by omega
  obtain ⟨low, high⟩ := aggregate keys (fun _ h => h) (by
    intro h
    rw [h, show total [] cap = 0 from rfl] at population
    omega)
  rw [population] at low high
  rw [← Nat.mul_add, ← Nat.mul_succ] at high
  refine ⟨Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left low), ?_, ?_⟩
  · have := Nat.lt_of_mul_lt_mul_left high
    omega
  · intro i hi
    have h := Nat.lt_of_lt_of_le (bracket i hi).1 (Nat.mul_le_mul_left (cap i) strict)
    rw [Nat.mul_comm (cap i) n] at h
    have lt := Nat.lt_of_mul_lt_mul_left h
    exact ⟨Nat.le_of_lt lt, fun _ => lt⟩

-- Drawing all remaining rows is different: a share can be a little
-- ABOVE capacity. An error strictly below half a row is enough to
-- distinguish the one-short floors from the full ones by remainder.
theorem rounded_residual (scale cap base rank : Nat) (rem : rank < scale)
    (low : 2 * (scale * cap) < 2 * (scale * base + rank) + scale)
    (high : 2 * (scale * base + rank) < 2 * (scale * cap) + scale) :
    base + (if scale / 2 < rank then 1 else 0) = cap := by
  have below : base ≤ cap := Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left
    (show scale * base < scale * (cap + 1) by rw [Nat.mul_succ]; omega))
  have above : cap ≤ base + 1 := Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left
    (show scale * cap < scale * (base + 1 + 1) by rw [Nat.mul_succ, Nat.mul_succ]; omega))
  split
  · have : base < cap := Nat.lt_of_mul_lt_mul_left (show scale * base < scale * cap by omega)
    omega
  · have : cap ≤ base := Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left
      (show scale * cap < scale * (base + 1) by rw [Nat.mul_succ]; omega))
    omega

-- Exact reference shares, with a common denominator. Comparing remainders
-- here is stronger than merely checking that the two side lengths add up.
def floorShare (cap : Nat → Nat) (n draws i : Nat) := cap i * draws / n
def remainder (cap : Nat → Nat) (n draws i : Nat) := cap i * draws % n

theorem exact_budget (keys : List Nat) (cap : Nat → Nat) (n draws : Nat)
    (population : total keys cap = n) (positive : 0 < n) (fits : draws ≤ n) :
    Budget keys draws cap (floorShare cap n draws) (remainder cap n draws) 0 := by
  let base := floorShare cap n draws
  let rank := remainder cap n draws
  have split (i : Nat) : n * base i + rank i = cap i * draws := Nat.div_add_mod _ _
  have bound (i : Nat) : rank i < n := Nat.mod_lt _ positive
  have shares (xs : List Nat) :
      n * total xs base ≤ total xs cap * draws ∧
      total xs cap * draws ≤ n * total xs base +
        n * xs.countP (fun i => decide (0 < rank i)) := by
    induction xs with
    | nil => simp [total]
    | cons i is ih =>
      have := split i
      have := bound i
      simp only [total, List.map_cons, List.sum_cons, List.countP_cons,
        decide_eq_true_eq, Nat.add_mul, Nat.mul_add] at ih ⊢
      split <;> simp only [Nat.mul_one, Nat.mul_zero] <;> omega
  obtain ⟨lo, hi⟩ := shares keys
  rw [population] at lo hi
  rw [← Nat.mul_add] at hi
  refine ⟨Nat.le_of_mul_le_mul_left lo positive, ?_, ?_⟩
  · have := Nat.le_of_mul_le_mul_left hi positive
    change draws - total keys base ≤ keys.countP (fun i => decide (0 < rank i))
    omega
  · intro i _
    have h := Nat.mul_le_mul_left (cap i) fits
    rw [Nat.mul_comm (cap i) n, ← split] at h
    exact ⟨Nat.le_of_mul_le_mul_left (show n * base i ≤ n * cap i by omega) positive,
      fun hr => Nat.lt_of_mul_lt_mul_left (show n * base i < n * cap i by
        change 0 < rank i at hr
        omega)⟩

theorem exact_quota (keys order : List Nat) (cap : Nat → Nat) (n draws : Nat)
    (population : total keys cap = n) (positive : 0 < n) (fits : draws ≤ n)
    (unique : keys.Nodup) (perm : order.Perm keys) (sorted : ranked (remainder cap n draws) order) :
    let q := quota keys draws (floorShare cap n draws) order
    total keys q = draws ∧
      (∀ i ∈ keys, q i ≤ cap i ∧ n * q i < cap i * draws + n ∧ cap i * draws < n * q i + n) ∧
      ∀ i ∈ keys, ∀ j ∈ keys, cap i * draws < n * q i → n * q j < cap j * draws →
        cap j * draws % n ≤ cap i * draws % n := by
  intro q
  obtain ⟨sum, bounds, priority⟩ := quota_bounds keys order draws 0 cap _ _ unique perm sorted
    (exact_budget keys cap n draws population positive fits)
  have split (i : Nat) : n * floorShare cap n draws i + remainder cap n draws i =
      cap i * draws := Nat.div_add_mod _ _
  have rem (i : Nat) : remainder cap n draws i < n := Nat.mod_lt _ positive
  refine ⟨sum, ?_, ?_⟩
  · intro i hi
    obtain ⟨capacity, lower, upper, extra⟩ := bounds i hi
    refine ⟨capacity, ?_⟩
    have a : n * floorShare cap n draws i ≤ n * q i := Nat.mul_le_mul_left n lower
    have b : n * q i ≤ n * (floorShare cap n draws i + 1) := Nat.mul_le_mul_left n upper
    rw [Nat.mul_add, Nat.mul_one] at b
    have := split i
    have := rem i
    by_cases more : floorShare cap n draws i < q i
    · have := extra more
      omega
    · have : q i = floorShare cap n draws i := Nat.le_antisymm (Nat.le_of_not_gt more) lower
      rw [this]
      omega
  · intro i hi j hj up down
    apply priority i hi j hj
    · exact Nat.lt_of_mul_lt_mul_left (Nat.lt_of_le_of_lt
        (Nat.le.intro (split i)) up)
    · have less : n * q j < n * (floorShare cap n draws j + 1) := by
        rw [Nat.mul_add, Nat.mul_one]
        have := split j
        have := rem j
        omega
      exact Nat.le_antisymm (Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left less))
        (bounds j hj).2.1

private theorem saturated (keys : List Nat) (q cap : Nat → Nat)
    (fits : ∀ i ∈ keys, q i ≤ cap i) (full : total keys q = total keys cap) :
    ∀ i ∈ keys, q i = cap i := by
  have le (xs : List Nat) (h : ∀ i ∈ xs, q i ≤ cap i) : total xs q ≤ total xs cap := by
    induction xs with
    | nil => exact Nat.le_refl _
    | cons i is ih =>
      exact Nat.add_le_add (h i (by simp)) (ih (fun j hj => h j (by simp [hj])))
  induction keys with
  | nil => simp
  | cons i is ih =>
    obtain ⟨one, rest⟩ := List.forall_mem_cons.mp fits
    have := le is rest
    rw [show total (i :: is) q = q i + total is q from rfl,
        show total (i :: is) cap = cap i + total is cap from rfl] at full
    exact List.forall_mem_cons.mpr ⟨by omega, ih rest (by omega)⟩

-- In pass two a share can round below its integer by a tiny amount.
-- When all such deficits are one and outrank the full classes, they are
-- repaired regardless of how the tied remainders were shuffled.
theorem second_pass (keys order : List Nat) (cap base rank : Nat → Nat) (cut : Nat)
    (unique : keys.Nodup) (perm : order.Perm keys) (sorted : ranked rank order)
    (rounded : ∀ i ∈ keys, base i + (if cut < rank i then 1 else 0) = cap i) :
    ∀ i ∈ keys, quota keys (total keys cap) base order i = cap i := by
  have equality : total keys base + keys.countP (fun i => decide (cut < rank i)) =
      total keys cap := by
    clear unique perm
    induction keys with
    | nil => simp [total]
    | cons i is ih =>
      obtain ⟨one, rest⟩ := List.forall_mem_cons.mp rounded
      have := ih rest
      simp only [total, List.map_cons, List.sum_cons, List.countP_cons, decide_eq_true_eq] at this ⊢
      omega
  have safe : Budget keys (total keys cap) cap base rank cut := by
    refine ⟨by omega, by omega, ?_⟩
    intro i hi
    have := rounded i hi
    split at this <;> omega
  obtain ⟨sum, bound, _⟩ := quota_bounds keys order _ cut cap base rank unique perm sorted safe
  exact saturated keys _ cap (fun i hi => (bound i hi).1) sum

-- The second pass uses the remaining counts, not a second independent
-- allocation from the original population.
theorem remaining_quota (keys order : List Nat) (n count cut : Nat)
    (cap train base rank : Nat → Nat) (unique : keys.Nodup) (population : total keys cap = n)
    (fits : count ≤ n) (size : total keys train = n - count)
    (bounded : ∀ i ∈ keys, train i ≤ cap i) (perm : order.Perm keys) (sorted : ranked rank order)
    (rounded : ∀ i ∈ keys, base i + (if cut < rank i then 1 else 0) = cap i - train i) :
    ∀ i ∈ keys, train i + quota keys count base order i = cap i := by
  let residual := fun i => cap i - train i
  have add (xs : List Nat) (ok : ∀ i ∈ xs, train i ≤ cap i) :
      total xs train + total xs residual = total xs cap := by
    induction xs with
    | nil => rfl
    | cons i is ih =>
      obtain ⟨one, rest⟩ := List.forall_mem_cons.mp ok
      have := ih rest
      simp only [total, residual, List.map_cons, List.sum_cons] at this ⊢
      omega
  have sum : total keys residual = count := by have := add keys bounded; omega
  have fill := second_pass keys order residual base rank cut unique perm sorted rounded
  rw [sum] at fill
  exact fun i hi => by rw [fill i hi]; exact Nat.add_sub_of_le (bounded i hi)

open CrossFit

structure Partition (n count : Nat) (split : Fold) : Prop where
  rows : (split.train ++ split.test).Perm (List.range n)
  training : split.train.length = n - count
  held : split.test.length = count

-- Regression and multiclass MLP use the first `count` shuffled rows as
-- the validation block. They do not separate the rows by target value.
def plain (s : Shuffle) (n count : Nat) : Fold :=
  let xs := s.apply [] (List.range n)
  ⟨xs.drop count, xs.take count⟩

theorem plain_holdout (s : Shuffle) (n count : Nat) (fits : count ≤ n) :
    Partition n count (plain s n count) := by
  have perm := s.perm [] (List.range n)
  refine ⟨List.perm_append_comm.trans ?_, ?_, ?_⟩
  · simp only [plain, List.take_append_drop]
    exact perm
  · simp [plain, perm.length_eq]
  · simp [plain, perm.length_eq, Nat.min_eq_left fits]

-- A class is shuffled once; training and validation consume adjacent
-- slices of that SAME permutation. Both combined lists are shuffled again.
def pool (s : Shuffle) (keys : List Nat) (piece : Nat → List Nat) :=
  s.apply [] (keys.flatMap piece)

def shuffledRows (s : Shuffle) (n : Nat) (label : Nat → Nat) (j : Nat) :=
  s.apply [j] (groupRows n label j)

def stratify (s : Shuffle) (n k : Nat) (label train held : Nat → Nat) : Fold :=
  let keys := observed n k label
  let rows := shuffledRows s n label
  ⟨pool s keys (fun j => (rows j).take (train j)),
   pool s keys (fun j => ((rows j).drop (train j)).take (held j))⟩

private theorem reassemble (keys : List Nat) (a b rows : Nat → List Nat)
    (cover : ∀ i ∈ keys, (a i ++ b i).Perm (rows i)) :
    (keys.flatMap a ++ keys.flatMap b).Perm (keys.flatMap rows) := by
  apply List.perm_iff_count.mpr
  intro i
  induction keys with
  | nil => rfl
  | cons j js ih =>
    obtain ⟨one, rest⟩ := List.forall_mem_cons.mp cover
    have h := one.count_eq i
    have := ih rest
    simp only [List.flatMap_cons, List.count_append] at h this ⊢
    omega

private theorem class_count (s : Shuffle) (keys : List Nat) (label : Nat → Nat)
    (piece : Nat → List Nat) (unique : keys.Nodup) (pureRows : ∀ j, ∀ i ∈ piece j, label i = j)
    (c : Nat) (seen : c ∈ keys) :
    (pool s keys piece).countP (fun i => label i == c) = (piece c).length := by
  rw [pool, (s.perm _ _).countP_eq]
  suffices count : ∀ xs : List Nat, xs.Nodup →
      (xs.flatMap piece).countP (fun i => label i == c) = if c ∈ xs then (piece c).length else 0 by
    rw [count keys unique, ite_eq_left seen]
  intro xs nodup
  induction xs with
  | nil => simp
  | cons j js ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp nodup
    rw [List.flatMap_cons, List.countP_append, ih tail]
    by_cases eq : j = c
    · subst j
      rw [List.countP_eq_length.mpr (fun i hi => beq_iff_eq.mpr (pureRows c i hi))]
      simp [fresh]
    · rw [List.countP_eq_zero.mpr (fun i hi h => eq ((pureRows j i hi).symm.trans
        (beq_iff_eq.mp h)))]
      simp [Ne.symm eq]

theorem shuffled_holdout (s : Shuffle) (n k count : Nat) (label train held : Nat → Nat)
    (valid : ∀ i < n, label i < k) (fits : count ≤ n)
    (size : total (observed n k label) train = n - count)
    (fill : ∀ j ∈ observed n k label, train j + held j = (groupRows n label j).length) :
    let split := stratify s n k label train held
    Partition n count split ∧ ∀ j ∈ observed n k label,
      split.train.countP (fun i => label i == j) = train j ∧
      split.test.countP (fun i => label i == j) = held j := by
  intro split
  let keys := observed n k label
  let rows := shuffledRows s n label
  let a := fun j => (rows j).take (train j)
  let b := fun j => ((rows j).drop (train j)).take (held j)
  obtain ⟨unique, _, groups⟩ := observed_groups n k label valid
  have perm (j : Nat) : (rows j).Perm (groupRows n label j) := s.perm _ _
  have length (j : Nat) (hj : j ∈ keys) : (rows j).length = train j + held j :=
    (perm j).length_eq.trans (fill j hj).symm
  have rest (j : Nat) (hj : j ∈ keys) : ((rows j).drop (train j)).length = held j := by
    rw [List.length_drop, length j hj, Nat.add_sub_cancel_left]
  have lengths (j : Nat) (hj : j ∈ keys) : (a j).length = train j ∧ (b j).length = held j := by
    simp [a, b, length j hj, rest j hj]
  have cover : (split.train ++ split.test).Perm (List.range n) := by
    apply ((s.perm [] (keys.flatMap a)).append (s.perm [] (keys.flatMap b))).trans
    apply List.Perm.trans _ groups
    apply reassemble
    intro i hi
    unfold a b
    rw [List.take_of_length_le (Nat.le_of_eq (rest i hi)), List.take_append_drop]
    exact perm i
  have training : split.train.length = n - count := by
    change (s.apply [] (keys.flatMap a)).length = _
    rw [(s.perm [] (keys.flatMap a)).length_eq, List.length_flatMap,
      List.map_congr_left (g := train) (fun i hi => (lengths i hi).1)]
    exact size
  have test : split.test.length = count := by
    have eq := cover.length_eq
    rw [List.length_append, List.length_range] at eq
    omega
  have pureRows (j : Nat) (i : Nat) (hi : i ∈ rows j) : label i = j :=
    beq_iff_eq.mp (List.mem_filter.mp ((perm j).mem_iff.mp hi)).2
  refine ⟨⟨cover, training, test⟩, fun j hj => ?_⟩
  exact ⟨(class_count s keys label a unique (fun c i hi => pureRows c i
      (List.mem_of_mem_take hi)) j hj).trans (lengths j hj).1,
    (class_count s keys label b unique (fun c i hi => pureRows c i
      (List.mem_of_mem_drop (List.mem_of_mem_take hi))) j hj).trans (lengths j hj).2⟩

-- Inputs from floor, stable sort and chunking. Use a common denominator
-- for the computed fractions so that the ranks retain ties and distances.
structure Pass (keys : List Nat) where
  base : Nat → Nat
  rank : Nat → Nat
  buckets : List (List Nat)
  cover : buckets.flatten.Perm keys
  ties : ∀ b ∈ buckets, ∀ i ∈ b, ∀ j ∈ b, rank i = rank j
  sorted : ranked rank buckets.flatten

def Pass.value {keys : List Nat} (p : Pass keys) (scale i : Nat) :=
  scale * p.base i + p.rank i

def Pass.sizes {keys : List Nat} (p : Pass keys) (s : Shuffle) (draws i : Nat) :=
  p.base i + if i ∈ awards s p.buckets (draws - total keys p.base) then 1 else 0

private theorem Pass.scan {keys : List Nat} (p : Pass keys) (s : Shuffle) (draws : Nat) :
    ∃ order, order.Perm keys ∧ ranked p.rank order ∧
      p.sizes s draws = quota keys draws p.base order := by
  obtain ⟨perm, sorted⟩ := shuffled_ties s p.rank p.buckets p.ties p.sorted
  refine ⟨_, perm.trans p.cover, sorted, ?_⟩
  funext i
  rw [Pass.sizes, award_prefix]
  rfl

-- Compose both allocation loops with the actual adjacent slices. In
-- particular, the second pass may visit nonempty tie buckets even when
-- there is only one possible allocation. Its draws need not be those of
-- either the first pass or the later row shuffles.
theorem two_pass_split (n k count scale : Nat) (label : Nat → Nat)
    (valid : ∀ i < n, label i < k) (positive : 0 < count) (fits : count < n)
    (first second : Pass (observed n k label)) (s t rows : Shuffle) :
    let keys := observed n k label
    let cap := fun j => (groupRows n label j).length
    let train := first.sizes s (n - count)
    let held := second.sizes t count
    let split := stratify rows n k label train held
    (∀ j ∈ keys, first.rank j < scale ∧
      n * first.value scale j < scale * (cap j * (n - count + 1)) ∧
      scale * (cap j * (n - count)) < n * first.value scale j + scale * cap j) →
      (∀ j ∈ keys, second.rank j < scale ∧
        2 * (scale * (cap j - train j)) < 2 * second.value scale j + scale ∧
        2 * second.value scale j < 2 * (scale * (cap j - train j)) + scale) →
      Partition n count split ∧ ∀ j ∈ keys,
        split.train.countP (fun i => label i == j) = train j ∧
        split.test.countP (fun i => label i == j) = cap j - train j := by
  intro keys cap train held split close residual
  obtain ⟨unique, _, groups⟩ := observed_groups n k label valid
  have population : total keys cap = n := by
    have h := groups.length_eq
    rw [List.length_flatMap, List.length_range] at h
    exact h
  obtain ⟨a, pa, sa, ea⟩ := first.scan s (n - count)
  obtain ⟨b, pb, sb, eb⟩ := second.scan t count
  have safe := rounded_budget keys n (n - count) scale cap first.base first.rank population
    (by omega) close
  have alloc := quota_bounds keys a _ _ _ _ _ unique pa sa safe
  rw [← ea] at alloc
  have fill : ∀ j ∈ keys, train j + held j = cap j := by
    unfold held
    rw [eb]
    apply remaining_quota keys b n count (scale / 2) cap train _ _ unique population
      (Nat.le_of_lt fits) alloc.1 (fun i hi => (alloc.2.1 i hi).1) pb sb
    intro j hj
    obtain ⟨small, low, high⟩ := residual j hj
    exact rounded_residual scale _ _ _ small low high
  obtain ⟨partition, counts⟩ := shuffled_holdout rows n k count label train held valid (Nat.le_of_lt fits)
    alloc.1 fill
  refine ⟨partition, fun j hj => ⟨(counts j hj).1, (counts j hj).2.trans ?_⟩⟩
  rw [← fill j hj, Nat.add_sub_cancel_left]

-- The order, label encoding and fitted prefix length are fixed. The
-- validation objective is allowed to change the stopping time or checkpoint.
theorem training_only {X Y : Type} {n count : Nat} {split : Fold}
    (partition : Partition n count split) (order : List Nat) (perm : order.Perm split.train)
    (x y : Nat → X) (agree : ∀ i < n, i ∉ split.test → x i = y i)
    (fit : List X → Y) :
    order.length = n - count ∧ order.Nodup ∧
      (∀ i ∈ order, i < n ∧ i ∉ split.test) ∧ fit (order.map x) = fit (order.map y) := by
  have rows := (perm.append_right split.test).trans partition.rows
  obtain ⟨unique, _, apart⟩ := List.nodup_append.mp (rows.symm.nodup List.nodup_range)
  have safe (i : Nat) (hi : i ∈ order) : i < n ∧ i ∉ split.test := by
    exact ⟨List.mem_range.mp (rows.mem_iff.mp (List.mem_append_left _ hi)),
      fun bad => apart i hi i bad rfl⟩
  refine ⟨perm.length_eq.trans partition.training, unique, safe, congrArg fit ?_⟩
  exact List.map_congr_left fun i hi => agree i (safe i hi).1 (safe i hi).2

-- One output logit, one or two declared classes. The first maximum of
-- [1-p,p] is the first column on equality. A one-class encoder can only
-- decode to class zero, even when its positive probability exceeds half.
def decoded (classes scale p : Nat) :=
  if classes = 1 then 0 else
    winner (fun j : Nat => Int.ofNat (if j = 0 then scale - p else p)) 0 [1]

theorem logit_class (classes scale p label : Nat) (vocabulary : classes = 1 ∨ classes = 2)
    (known : label < classes) (probability : p ≤ scale) :
    decoded classes scale p < classes ∧
      (decoded classes scale p = label ↔
        classes = 1 ∨ (if scale < 2 * p then 1 else 0) = label) := by
  rcases vocabulary with rfl | rfl
  · simp [decoded, show label = 0 by omega]
  · simp [decoded, winner, show scale - p < p ↔ scale < 2 * p by omega]
    split <;> omega

-- With a fixed positive validation mass it suffices to compare hit
-- numerators. For a sole class all layers tie, so keep epoch index zero.
theorem single_label_restore (ids : List Nat) (weight : Nat → Nat)
    (mass : 0 < total ids weight) (epochs scale : Nat) (ran : 0 < epochs)
    (prob : Nat → Nat → Nat) :
    let hits := fun e => total ids fun i =>
      if decoded 1 scale (prob e i) = 0 then weight i else 0
    (∀ e, hits e = total ids weight ∧ 0 < hits e) ∧
      bestIndex (fun e => Int.ofNat (hits e)) epochs = 0 := by
  intro hits
  have full (e : Nat) : hits e = total ids weight := by simp [hits, decoded]
  refine ⟨fun e => ⟨full e, (full e).symm ▸ mass⟩, ?_⟩
  have best := best_index (fun e => Int.ofNat (hits e)) epochs ran
  exact Nat.eq_zero_of_le_zero ((best.2 0 ran).2 (by simp only [full]))

end Holdout
