import FoldMeans
import IndicatorRows
import SparseVariance

namespace RowUnits

open SparseVariance (Row Ordered)
open IndicatorRows (Canonical)

-- The input to the native filter has one reading per stored position.
-- For repeated coordinates Python first compares the exact total, then
-- leaves one bit followed by zeros for the storage conversion to sum.
def bit (cut x : Rat) : Rat := if cut < x then 1 else 0

theorem repeated_cut (cut : Rat) (x : Rat) (xs : List Rat) :
    let b := bit cut (x :: xs).sum
    bit 0 (b :: List.replicate xs.length 0).sum = b := by
  have zeros (n : Nat) : (List.replicate n (0 : Rat)).sum = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ, List.sum_cons, ih, Rat.add_zero]
  simp only [List.sum_cons, zeros, Rat.add_zero]
  unfold bit
  split <;> simp <;> decide

-- Dtype bounds are tested before converting the cutoff to a storage
-- integer. Out-of-range floors can never wrap around into the interval.
theorem integer_cut (cut : Rat) {lo x hi : Int} (low : lo ≤ x) (high : x ≤ hi) :
    (if cut.floor < lo then true else if hi ≤ cut.floor then false
      else decide (cut.floor < x)) = true ↔ bit cut x = 1 := by
  have := Rat.floor_lt_iff (a := cut) (x := x)
  simp only [bit, ite_eq_left_iff]
  split <;> grind

-- A largest representable value at or below the requested threshold
-- suffices. The actual rounding direction and nextafter are tested.
theorem grid_cut (grid : Rat → Prop) {cut down : Rat} (lower : down ≤ cut)
    (greatest : ∀ x, grid x → x ≤ cut → x ≤ down) {x : Rat} (stored : grid x) :
    bit down x = bit cut x := by
  have := greatest x stored
  unfold bit
  split <;> split <;> grind

theorem implicit_bit (cut : Rat) : bit cut 0 = 0 ↔ 0 ≤ cut := by
  unfold bit
  split <;> grind

def hits (cut : Rat) (r : Row Rat) :=
  (r.filter fun e => decide (cut < e.2)).map Prod.fst

theorem hit_columns {r : Row Rat} {cut : Rat} (sorted : Ordered r) (guard : 0 ≤ cut) (j : Nat) :
    j ∈ hits cut r ↔ bit cut ((r.lookup j).getD 0) = 1 := by
  have test (x : Rat) : bit cut x = 1 ↔ cut < x := by unfold bit; split <;> grind
  rw [test]
  induction r with
  | nil => simp [hits, Rat.not_lt.mpr guard]
  | cons e r ih =>
    obtain ⟨k, x⟩ := e
    obtain ⟨lt, rest⟩ := List.pairwise_cons.mp sorted
    by_cases atHead : j = k
    · subst k
      have absent : j ∉ hits cut r := by
        intro mem
        obtain ⟨p, hp, eq⟩ := List.mem_map.mp mem
        exact Nat.ne_of_lt (lt p (List.mem_filter.mp hp).1) eq.symm
      by_cases h : cut < x <;> simp [hits, h] at absent ⊢ <;> assumption
    · have tail := ih rest
      have miss : (j == k) = false := by simp [atHead]
      rw [List.lookup_cons, miss]
      by_cases h : cut < x <;> simpa [hits, h, atHead, Ne.symm atHead] using tail

theorem packed_hits {rows : List (Row Rat)} {i width : Nat} {r : Row Rat}
    {cut : Rat} (guard : 0 ≤ cut) (atRow : rows[i]? = some r)
    (sorted : Ordered r) (inside : ∀ e ∈ r, e.1 < width) :
    let buf := IndicatorRows.pack (rows.map (hits cut))
    ∃ xs, IndicatorRows.read buf i = some xs ∧ Canonical width xs ∧
      ∀ j, j ∈ xs ↔ bit cut ((r.lookup j).getD 0) = 1 := by
  refine ⟨hits cut r, by simp [IndicatorRows.read_packed, atRow],
    ⟨List.pairwise_map.mpr (sorted.filter _), ?_⟩, hit_columns sorted guard⟩
  intro j hj
  obtain ⟨e, h, rfl⟩ := List.mem_map.mp hj
  exact inside e (List.mem_filter.mp h).1

-- None is an implicit zero; some 0 is stored. This also works for
-- non-associative accumulator updates as long as zeros are neutral.
abbrev Slots := List (Option Rat)
def dense (row : Slots) := row.map (·.getD 0)
def stored (row : Slots) := row.filterMap id

theorem skip_zeros {S : Type} (step : S → Rat → S) (neutral : ∀ s, step s 0 = s)
    (row : Slots) (start : S) :
    (stored row).foldl step start = (dense row).foldl step start := by
  induction row generalizing start with
  | nil => rfl
  | cons x row ih =>
    cases x <;> simp [stored, dense, neutral] at ih ⊢ <;> apply ih

theorem sparse_map (f : Rat → Rat) (neutral : f 0 = 0) (row : Slots) :
    let out := row.map (Option.map f)
    stored out = (stored row).map f ∧ dense out = (dense row).map f := by
  constructor
  · simp [stored, List.filterMap_map, List.map_filterMap, Function.comp_def]
  · simp only [dense, List.map_map, List.map_eq_map_iff]
    intro x _
    cases x <;> simp [neutral]

-- High parts may be arbitrary approximations. Only the residual,
-- its accumulation and the final addition are modeled as exact.
def accumulate (add : Rat → Rat → Rat) (s : Rat × Rat) (x : Rat) :=
  let high := add s.1 x
  (high, s.2 + FoldMeans.residual s.1 x high)

theorem corrected_mass (add : Rat → Rat → Rat) (xs : List Rat) (s : Rat × Rat) :
    let out := xs.foldl (accumulate add) s
    out.1 + out.2 = s.1 + s.2 + xs.sum := by
  induction xs generalizing s with
  | nil => simp [Rat.add_zero]
  | cons x xs ih =>
    simp only [List.foldl_cons, List.sum_cons, ih, accumulate]
    have := FoldMeans.residual_pair s.1 x (add s.1 x)
    grind

theorem sparse_mass (add : Rat → Rat → Rat) (zero : ∀ x, add x 0 = x)
    (term : Rat → Rat) (skip : term 0 = 0) (row : Slots) :
    ((stored row).map term).foldl (accumulate add) (0, 0) =
      ((dense row).map term).foldl (accumulate add) (0, 0) := by
  rw [List.foldl_map, List.foldl_map]
  apply skip_zeros
  intro s
  simp only [skip, accumulate, zero]
  have := FoldMeans.residual_pair s.1 0 s.1
  have h : FoldMeans.residual s.1 0 s.1 = 0 := by grind
  simp [h, Rat.add_zero]

def peak (xs : List Rat) := (xs.map Rat.abs).foldl max 0
def scaled (xs : List Rat) (d : Rat) := xs.map (· / d)
def l1 (xs : List Rat) := (xs.map Rat.abs).sum
def energy (xs : List Rat) := (xs.map fun x => x*x).sum

private theorem peak_bounds (xs : List Rat) (start : Rat) :
    let high := (xs.map Rat.abs).foldl max start
    start ≤ high ∧ (∀ x ∈ xs, x.abs ≤ high) ∧ (high = start ∨ ∃ x ∈ xs, x.abs = high) := by
  induction xs generalizing start with
  | nil => simp
  | cons x xs ih =>
    have := ih (max start x.abs)
    simp only [List.map_cons, List.foldl_cons, List.mem_cons]
    simp only [Rat.max_def] at this ⊢
    split <;> grind only

theorem zero_row (xs : List Rat) : peak xs = 0 ↔ ∀ x ∈ xs, x = 0 := by
  obtain ⟨_, bound, attains⟩ := peak_bounds xs 0
  unfold peak
  constructor
  · intro eq x hx
    have := bound x hx
    rcases Rat.le_total (a := 0) (b := x) with h | h
    · rw [Rat.abs_of_nonneg h] at this; grind
    · rw [Rat.abs_of_nonpos h] at this; grind
  · intro zero
    rcases attains with eq | ⟨x, hx, eq⟩
    · exact eq
    · simpa [zero x hx] using eq.symm

theorem sparse_peak (row : Slots) : peak (stored row) = peak (dense row) := by
  suffices ∀ s : Rat, 0 ≤ s → ((stored row).map Rat.abs).foldl max s =
      ((dense row).map Rat.abs).foldl max s from this 0 (by simp)
  induction row with
  | nil => intros; rfl
  | cons v row ih =>
    intro s hs
    cases v with
    | none =>
      have eq : max s 0 = s := by rw [Rat.max_def]; split <;> grind
      simpa [stored, dense, eq] using ih s hs
    | some x =>
      have h : 0 ≤ max s x.abs := by rw [Rat.max_def]; split <;> grind
      simpa [stored, dense] using ih _ h

-- Finish receives the accumulated mass and a signed, rescaled reading.
-- For L2 it can take the square root before dividing, and for maximum
-- normalization it can ignore the mass and return the reading unchanged.
def normalize (add : Rat → Rat → Rat) (term : Rat → Rat) (finish : Rat → Rat → Rat)
    (xs : List Rat) :=
  if peak xs = 0 then xs else
    let ys := scaled xs (peak xs)
    let s := (ys.map term).foldl (accumulate add) (0, 0)
    ys.map (finish (s.1 + s.2))

theorem sparse_output (add : Rat → Rat → Rat) (term : Rat → Rat) (finish : Rat → Rat → Rat)
    (zero : ∀ x, add x 0 = x) (skip : term 0 = 0) (keep : ∀ s, finish s 0 = 0) (row : Slots) :
    ∃ out : Slots, out.map Option.isSome = row.map Option.isSome ∧
      stored out = normalize add term finish (stored row) ∧
      dense out = normalize add term finish (dense row) := by
  unfold normalize
  rw [sparse_peak]
  split
  · exact ⟨row, rfl, rfl, rfl⟩
  let first := row.map (Option.map (· / peak (dense row)))
  obtain ⟨a, b⟩ := sparse_map (· / peak (dense row)) (by simp [Rat.div_def]) row
  change stored first = scaled (stored row) (peak (dense row)) at a
  change dense first = scaled (dense row) (peak (dense row)) at b
  rw [← a, ← b]
  dsimp only
  rw [sparse_mass add zero term skip first]
  let s := ((dense first).map term).foldl (accumulate add) (0, 0)
  refine ⟨_, ?_, sparse_map (finish (s.1 + s.2)) (keep _) first⟩
  simp only [first, List.map_map, List.map_eq_map_iff]
  intro x _
  cases x <;> rfl

private theorem abs_div (x : Rat) {d : Rat} (pos : 0 < d) :
    (x / d).abs = x.abs / d := by
  have inv := Rat.le_of_lt (Rat.inv_pos.mpr pos)
  simp only [Rat.div_def]
  rcases Rat.le_total (a := 0) (b := x) with h | h
  · rw [Rat.abs_of_nonneg h, Rat.abs_of_nonneg (Rat.mul_nonneg h inv)]
  · have := Rat.mul_le_mul_of_nonneg_right h inv
    rw [Rat.abs_of_nonpos h, Rat.abs_of_nonpos (by grind)]
    grind

theorem max_unit {xs : List Rat} (nz : peak xs ≠ 0) :
    peak (scaled xs (peak xs)) = 1 := by
  have pos : 0 < peak xs := by
    have : 0 ≤ peak xs := (peak_bounds xs 0).1
    grind
  have inv := Rat.le_of_lt (Rat.inv_pos.mpr pos)
  have cancel := Rat.mul_inv_cancel _ nz
  obtain ⟨_, upper, hit⟩ := peak_bounds xs 0
  obtain ⟨_, lower, last⟩ := peak_bounds (scaled xs (peak xs)) 0
  apply Rat.le_antisymm
  · rcases last with h | ⟨y, hy, eq⟩
    · change peak (scaled xs (peak xs)) = 0 at h
      rw [h]; decide
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
    rw [abs_div x pos, Rat.div_def] at eq
    have bound : x.abs * (peak xs)⁻¹ ≤ peak xs * (peak xs)⁻¹ :=
      Rat.mul_le_mul_of_nonneg_right (upper x hx) inv
    change x.abs * (peak xs)⁻¹ = peak _ at eq
    grind
  · obtain ⟨x, hx, eq⟩ := hit.resolve_left nz
    have h := lower _ (List.mem_map_of_mem hx)
    have same : x.abs = peak xs := eq
    change (x / peak xs).abs ≤ peak (scaled xs (peak xs)) at h
    rw [abs_div x pos, same, Rat.div_def, cancel] at h
    exact h

theorem l1_units (xs : List Rat) {d : Rat} (pos : 0 < d) :
    l1 (scaled xs d) = l1 xs / d := by
  induction xs with
  | nil => simp [l1, scaled, Rat.div_def]
  | cons x xs ih =>
    simp only [scaled, l1, List.map_cons, List.sum_cons, abs_div x pos] at ih ⊢
    rw [ih]
    simp only [Rat.div_def]; grind

theorem square_units (xs : List Rat) (d : Rat) :
    energy (scaled xs d) = energy xs / (d*d) := by
  induction xs with
  | nil => simp [energy, scaled, Rat.div_def]
  | cons x xs ih =>
    simp only [scaled, energy, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    simp only [Rat.div_def, Rat.inv_mul_rev]; grind

theorem positive_masses {xs : List Rat} (nz : peak xs ≠ 0) :
    0 < peak xs ∧ 0 < l1 xs ∧ 0 < energy xs := by
  have atLeast (term : Rat → Rat) (pos : ∀ x, 0 ≤ term x) (ys : List Rat) :
      0 ≤ (ys.map term).sum ∧ ∀ x ∈ ys, term x ≤ (ys.map term).sum := by
    induction ys with
    | nil => simp
    | cons y ys ih =>
      have := pos y
      simp only [List.map_cons, List.sum_cons, List.mem_cons]
      grind
  have upper := (peak_bounds xs 0).1
  have hp : 0 < peak xs := by change 0 ≤ peak xs at upper; grind
  obtain ⟨x, hx, eq⟩ := (peak_bounds xs 0).2.2.resolve_left nz
  have ax : 0 < x.abs := eq.symm ▸ hp
  have square (y : Rat) : y*y = y.abs*y.abs := by
    rcases Rat.le_total (a := 0) (b := y) with h | h
    · rw [Rat.abs_of_nonneg h]
    · rw [Rat.abs_of_nonpos h]; grind
  have nonneg (y : Rat) : 0 ≤ y*y := by
    rw [square]; exact Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg
  have a := (atLeast Rat.abs (fun _ => Rat.abs_nonneg) xs).2 x hx
  have b := (atLeast _ nonneg xs).2 x hx
  have c : 0 < x*x := by rw [square]; exact Rat.mul_pos ax ax
  exact ⟨hp, by unfold l1; grind only, by unfold energy; grind only⟩

theorem l1_unit (xs : List Rat) {d : Rat} (pos : 0 < d) (mass : 0 < l1 xs) :
    let first := scaled xs d
    scaled first (l1 first) = scaled xs (l1 xs) ∧ l1 (scaled first (l1 first)) = 1 := by
  dsimp only
  have eq : scaled (scaled xs d) (l1 (scaled xs d)) = scaled xs (l1 xs) := by
    rw [l1_units _ pos, scaled, scaled, List.map_map, scaled]
    apply List.map_congr_left
    intro x _
    simp only [Function.comp_apply, Rat.div_def, Rat.inv_mul_rev, Rat.inv_inv]
    have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
    grind
  rw [eq, l1_units _ mass, Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt mass)]
  exact ⟨rfl, rfl⟩

-- Work with squares of the L2 outputs. The square root itself need
-- not be rational; neither it nor a floating-point error bound is assumed.
def shares (xs : List Rat) := xs.map fun x => x*x / energy xs

theorem l2_unit (xs : List Rat) {d : Rat} (pos : 0 < d) (nz : energy xs ≠ 0) :
    shares (scaled xs d) = shares xs ∧ (shares (scaled xs d)).sum = 1 := by
  have eq : shares (scaled xs d) = shares xs := by
    rw [shares, square_units, scaled, List.map_map, shares]
    apply List.map_congr_left
    intro x _
    simp only [Function.comp_apply, Rat.div_def, Rat.inv_mul_rev, Rat.inv_inv]
    have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
    grind
  have total (ys : List Rat) : (ys.map fun x => x*x / energy xs).sum = energy ys / energy xs := by
    induction ys with
    | nil => simp [energy, Rat.div_def]
    | cons x ys ih =>
      simp only [energy, List.map_cons, List.sum_cons, Rat.div_def] at ih ⊢
      grind
  rw [eq, shares, total, Rat.div_def, Rat.mul_inv_cancel _ nz]
  exact ⟨rfl, rfl⟩

end RowUnits
