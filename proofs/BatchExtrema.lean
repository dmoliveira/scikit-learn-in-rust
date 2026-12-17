import SparseVariance

namespace BatchExtrema

-- In one feature, use an integer grid common to the finite readings.
-- Maxima, negated minima and maximum magnitudes all use the same merge.
abbrev Batch := List (Option Int)
def values (b : Batch) := b.filterMap id
def peak (key : Int → Int) (b : Batch) := ((values b).map key).max?
def merge (old batch : Option Int) : Option Int := do
  return max (← old) (← batch)

def resume (key : Int → Int) (first : Batch) (rest : List Batch) :=
  rest.foldl (fun old b => merge old (peak key b)) (peak key first)

theorem peak_spec (key : Int → Int) (b : Batch) (m : Int) :
    peak key b = some m ↔ (∃ x ∈ values b, key x = m) ∧ ∀ x ∈ values b, key x ≤ m := by
  simp [peak, List.max?_eq_some_iff, List.mem_map]

theorem no_readings (key : Int → Int) (b : Batch) :
    peak key b = none ↔ ∀ x ∈ b, x = none := by
  simp [peak, List.max?_eq_none_iff, values, List.filterMap_eq_nil_iff]

private theorem absent (key : Int → Int) (b : Batch) :
    peak key b = none ↔ values b = [] := by
  simp [peak, List.max?_eq_none_iff]

theorem append_peak (key : Int → Int) {a b : Batch} (ha : values a ≠ []) (hb : values b ≠ []) :
    merge (peak key a) (peak key b) = peak key (a ++ b) := by
  obtain ⟨p, left⟩ := Option.isSome_iff_exists.mp
    (Option.isSome_iff_ne_none.mpr (mt (absent key a).mp ha))
  obtain ⟨q, right⟩ := Option.isSome_iff_exists.mp
    (Option.isSome_iff_ne_none.mpr (mt (absent key b).mp hb))
  rw [left, right]
  obtain ⟨⟨x, hx, px⟩, low⟩ := (peak_spec _ _ _).mp left
  obtain ⟨⟨y, hy, qy⟩, high⟩ := (peak_spec _ _ _).mp right
  have both : values (a ++ b) = values a ++ values b := List.filterMap_append
  symm
  apply (peak_spec key (a ++ b) (max p q)).mpr
  rw [both]
  constructor
  · rw [Int.max_def]
    split
    · exact ⟨y, List.mem_append_right _ hy, qy⟩
    · exact ⟨x, List.mem_append_left _ hx, px⟩
  · intro z hz
    rcases List.mem_append.mp hz with mem | mem
    · have := low _ mem; omega
    · have := high _ mem; omega

def complete (bs : List Batch) := bs.all (fun b => !(values b).isEmpty)

private theorem stuck (key : Int → Int) (bs : List Batch) :
    bs.foldl (fun old b => merge old (peak key b)) none = none := by
  induction bs with
  | nil => rfl
  | cons b bs ih => exact ih

-- Missing rows are ignored inside a batch. An entire missing batch
-- poisons both subsequent endpoints, even after a reload.
theorem history (key : Int → Int) (first : Batch) (rest : List Batch) :
    resume key first rest =
      if complete (first :: rest) then peak key (first :: rest).flatten else none := by
  induction rest generalizing first with
  | nil =>
    by_cases h : values first = []
    · simp [resume, complete, h, (absent key first).mpr h]
    · simp [resume, complete, h]
  | cons b rest ih =>
    rw [resume, List.foldl_cons]
    by_cases a : values first = []
    · rw [(absent key first).mpr a]
      simpa [complete, a, merge] using stuck key rest
    by_cases c : values b = []
    · rw [(absent key b).mpr c]
      have bad : merge (peak key first) none = none := by cases peak key first <;> rfl
      rw [bad, stuck]
      simp [complete, c]
    rw [append_peak key a c]
    have joined : values (first ++ b) ≠ [] := by
      rw [show values (first ++ b) = values first ++ values b from List.filterMap_append]
      exact fun h => a (List.append_eq_nil_iff.mp h).1
    change resume key (first ++ b) rest = _
    rw [ih]
    simp [complete, a, c, joined, List.append_assoc]

theorem lost_batch (key : Int → Int) (first : Batch) (rest : List Batch) :
    resume key first rest = none ↔ ∃ b ∈ first :: rest, ∀ x ∈ b, x = none := by
  rw [history]
  split
  next ok =>
    have observed : ∀ b ∈ first :: rest, values b ≠ [] := by simpa [complete] using ok
    rw [absent]
    have head := observed first (by simp)
    have nonempty : values (first :: rest).flatten ≠ [] := by
      rw [List.flatten_cons, values, List.filterMap_append]
      exact fun h => head (List.append_eq_nil_iff.mp h).1
    exact iff_of_false nonempty (by
      rintro ⟨b, hb, all⟩
      exact observed b hb ((absent key _).mp ((no_readings _ _).mpr all)))
  next fail =>
    obtain ⟨b, hb, h⟩ := List.all_eq_false.mp (Bool.eq_false_iff.mpr fail :
      (first :: rest).all (fun b => !(values b).isEmpty) = false)
    exact iff_of_true rfl ⟨b, hb, (no_readings key b).mp ((absent _ _).mpr (by simpa using h))⟩

-- The exact criterion for a split to change an endpoint: at least
-- one entirely missing group and at least one measured value overall.
theorem split_difference (key : Int → Int) (first : Batch) (rest : List Batch) :
    resume key first rest ≠ peak key (first :: rest).flatten ↔
      (∃ b ∈ first :: rest, ∀ x ∈ b, x = none) ∧
      (∃ x ∈ (first :: rest).flatten, x ≠ none) := by
  rw [← lost_batch key first rest]
  have seen (b : Batch) : (∃ x ∈ b, x ≠ none) ↔ peak key b ≠ none := by
    rw [Ne, no_readings]
    simp
  rw [seen, history]
  split <;> grind

theorem endpoints (b : Batch) (lo hi : Int) :
    peak (fun x => -x) b = some (-lo) ∧ peak id b = some hi ↔
      lo ∈ values b ∧ hi ∈ values b ∧ ∀ x ∈ values b, lo ≤ x ∧ x ≤ hi := by
  simp only [peak_spec, id_eq]
  constructor
  · rintro ⟨⟨⟨x, hx, eq⟩, low⟩, ⟨⟨y, hy, rfl⟩, high⟩⟩
    have : x = lo := by omega
    exact ⟨this ▸ hx, hy, fun z hz => ⟨by have := low z hz; omega, high z hz⟩⟩
  · rintro ⟨hl, hh, bound⟩
    exact ⟨⟨⟨lo, hl, rfl⟩, fun z hz => Int.neg_le_neg (bound z hz).1⟩,
      ⟨⟨hi, hh, rfl⟩, fun z hz => (bound z hz).2⟩⟩

def mag (x : Int) : Int := x.natAbs

theorem magnitude_endpoints {b : Batch} {lo hi : Int}
    (low : peak (fun x => -x) b = some (-lo)) (high : peak id b = some hi) :
    peak mag b = some (max (-lo) hi) := by
  obtain ⟨hl, hh, bounds⟩ := (endpoints b lo hi).mp ⟨low, high⟩
  have := (bounds hi hh).1
  rw [peak_spec]
  constructor
  · by_cases h : -lo ≤ hi
    · exact ⟨hi, hh, by unfold mag; omega⟩
    · exact ⟨lo, hl, by unfold mag; omega⟩
  · intro z hz
    have := bounds z hz
    unfold mag
    omega

open SparseVariance (Column Row Ordered column observed stored seen count)

-- The sparse pass starts at the old (nonnegative) raw maximum, or
-- zero on the first batch. Count stored NaNs without touching empty rows.
def step (state : Nat × Int) (v : Option Int) : Nat × Int :=
  match v with
  | none => (state.1 + 1, state.2)
  | some x => (state.1, max state.2 (mag x))

theorem scan_bound (xs : Batch) (n : Nat) (a bound : Int) :
    (xs.foldl step (n, a)).1 = n + xs.countP Option.isNone ∧
    ((xs.foldl step (n, a)).2 ≤ bound ↔
      a ≤ bound ∧ ∀ x ∈ values xs, mag x ≤ bound) := by
  induction xs generalizing a n with
  | nil => simp [values]
  | cons v xs ih =>
    cases v with
    | none =>
      simpa [step, values, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using ih (n+1) a
    | some x =>
      simpa [step, values, Int.max_le, and_assoc] using ih n (max a (mag x))

def finish (rows : Nat) (state : Nat × Int) :=
  if state.1 = rows then none else some state.2

theorem sparse_max (c : Column) {prior : Int} (nonneg : 0 ≤ prior) :
    finish c.length ((stored c).foldl step (0, prior)) =
      merge (some prior) ((observed c).map mag).max? := by
  let scan := (stored c).foldl step (0, prior)
  have gaps : scan.1 = (stored c).countP Option.isNone := by
    simpa using (scan_bound (stored c) 0 prior 0).1
  have cap : scan.1 ≤ c.length := by
    rw [gaps]
    exact Nat.le_trans List.countP_le_length (List.length_filterMap_le _ _)
  have missing : scan.1 = c.length ↔ observed c = [] := by
    have eq : count c = c.length - scan.1 := by rw [gaps]; rfl
    rw [← List.length_eq_zero_iff, ← (SparseVariance.observation_counts c).1, eq]
    omega
  have bound (k : Int) : scan.2 ≤ k ↔ prior ≤ k ∧ ∀ x ∈ observed c, mag x ≤ k := by
    simp only [(SparseVariance.observed_entries c).mem_iff]
    have same : values (stored c) = seen c := rfl
    have h := (scan_bound (stored c) 0 prior k).2
    rw [same] at h
    change scan.2 ≤ k ↔ _ at h
    rw [h]
    simp only [List.forall_mem_append, List.mem_replicate]
    exact ⟨fun ⟨le, seenBound⟩ => ⟨le, seenBound, fun x hx => by
        rw [hx.2]; exact Int.le_trans nonneg le⟩, fun h => ⟨h.1, h.2.1⟩⟩
  change finish _ scan = _
  simp only [finish, missing]
  cases eq : ((observed c).map mag).max? with
  | none =>
    have no := List.max?_eq_none_iff.mp eq
    simp [List.map_eq_nil_iff.mp no, merge]
  | some m =>
    have spec := List.max?_eq_some_iff.mp eq
    have nonempty : observed c ≠ [] := by intro h; simp [h] at eq
    obtain ⟨x, hx, value⟩ := List.mem_map.mp spec.1
    have upper := (bound (max prior m)).mpr ⟨by omega, fun y hy => by
      have := spec.2 _ (List.mem_map_of_mem hy)
      omega⟩
    have lower := (bound scan.2).mp (Int.le_refl _)
    have := lower.2 x hx
    have equal : scan.2 = max prior m := by omega
    simp [nonempty, equal, merge]

-- Connect the flat CSR loop to the preceding per-column specification.
theorem indexed_max (rows : List (Row (Option Int))) (sorted : ∀ r ∈ rows, Ordered r)
    (prior : Nat → Int) (j : Nat) (nonneg : 0 ≤ prior j) :
    finish rows.length (rows.flatten.foldl (SparseVariance.update (fun _ => step))
      (fun k => (0, prior k)) j) =
      merge (some (prior j)) ((observed (column rows j)).map mag).max? := by
  have scan := SparseVariance.column_scan [rows] (by simpa) (fun _ => step)
    (fun k => (0, prior k)) j
  simp only [List.flatten_cons, List.flatten_nil, List.append_nil, List.foldl_cons,
    List.foldl_nil] at scan
  rw [scan, ← sparse_max _ nonneg]
  simp [column]

-- Robust scaling uses sorted observed readings. For the quartiles
-- and median, keep the zero-based rank in quarters of an index.
def rank (n k : Nat) := (n-1)*k
def left (p : Nat) := p / 4
def right (p : Nat) := (p+3) / 4

theorem rank_neighbors {n k : Nat} (nonempty : 0 < n) (q : k ≤ 4) :
    let p := rank n k
    left p ≤ right p ∧ right p < n ∧ right p ≤ left p + 1 ∧
      (left p = right p ↔ p % 4 = 0) := by
  have := Nat.mul_le_mul_left (n-1) q
  simp only [rank, left, right]
  omega

theorem reflected_quartiles (n : Nat) :
    left (rank n 1) + right (rank n 3) = n-1 ∧
    right (rank n 1) + left (rank n 3) = n-1 := by
  unfold left right rank
  omega

-- Four times the interpolated reading, before floating-point rounding.
def interpolate (x : Nat → Int) (p : Nat) : Int :=
  ((4 - p%4 : Nat) : Int) * x (left p) + (p%4 : Nat) * x (right p)

theorem median_slots (x : Nat → Int) (k : Nat) :
    interpolate x (rank (2*k+1) 2) = 4 * x k ∧
    interpolate x (rank (2*k+2) 2) = 2 * (x k + x (k+1)) := by
  let a := rank (2*k+1) 2
  let b := rank (2*k+2) 2
  have odd : left a = k ∧ right a = k ∧ a%4 = 0 := by unfold a left right rank; omega
  have even : left b = k ∧ right b = k+1 ∧ b%4 = 2 := by unfold b left right rank; omega
  change interpolate x a = _ ∧ interpolate x b = _
  simp [interpolate, odd.1, odd.2.1, odd.2.2, even.1, even.2.1, even.2.2]
  omega

theorem interpolate_bounds (x : Nat → Int) (p : Nat) (order : x (left p) ≤ x (right p)) :
    4 * x (left p) ≤ interpolate x p ∧ interpolate x p ≤ 4 * x (right p) ∧
    (interpolate x p = 4 * x (left p) ↔ x (left p) = x (right p)) ∧
    (interpolate x p = 4 * x (right p) ↔ x (left p) = x (right p)) := by
  have part : p%4 = 0 ∨ p%4 = 1 ∨ p%4 = 2 ∨ p%4 = 3 := by omega
  rcases part with h | h | h | h
  · have eq : right p = left p := by unfold right left; omega
    simp [interpolate, h, eq]
  all_goals simp [interpolate, h] <;> omega

-- Even a varying column can have zero interquartile range. The
-- outermost two supporting samples, not the global range, decide it.
theorem zero_iqr (x : Nat → Int) (n : Nat) (nonempty : 0 < n)
    (sorted : ∀ i j, i ≤ j → j < n → x i ≤ x j) :
    let lo := rank n 1
    let hi := rank n 3
    interpolate x lo ≤ interpolate x hi ∧
      (interpolate x lo = interpolate x hi ↔ x (left lo) = x (right hi)) := by
  by_cases two : n = 2
  · have := sorted 0 1 (by decide) (by omega)
    subst n
    simp [rank, interpolate, left, right]
    omega
  have l := rank_neighbors nonempty (by decide : 1 ≤ 4)
  have h := rank_neighbors nonempty (by decide : 3 ≤ 4)
  have gap : right (rank n 1) ≤ left (rank n 3) := by unfold right left rank; omega
  have a := sorted _ _ l.1 l.2.1
  have b := sorted _ _ gap (Nat.lt_of_le_of_lt h.1 h.2.1)
  have c := sorted _ _ h.1 h.2.1
  have := interpolate_bounds x (rank n 1) a
  have := interpolate_bounds x (rank n 3) c
  dsimp only
  omega

end BatchExtrema
