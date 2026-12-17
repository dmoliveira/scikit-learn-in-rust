import Std

namespace ProductDigits

-- The rare exact-product path uses signed radix 2^20 coefficients.
-- Work with integer significands supplied by the binary64 decoder.
abbrev radix : Int := 1048576

theorem aligned_product (a b shift : Nat) (ha : a < 2^53) (hb : b < 2^53)
    (inDigit : shift < 20) : (2*a*b) <<< shift < 2^127 := by
  rw [Nat.shiftLeft_eq]
  have prod : a*b < 2^106 := Nat.mul_lt_mul_of_lt_of_lt (c := 2^53) (d := 2^53) ha hb
  have span : 2^shift < 2^20 := Nat.pow_lt_pow_right (by decide) inDigit
  rw [Nat.mul_assoc 2 a b]
  have double : 2*(a*b) < 2^107 := by omega
  exact Nat.mul_lt_mul_of_lt_of_lt (c := 2^107) (d := 2^20) double span

-- The third multiplication uses two signed pieces of the first
-- product; truncating division also works on negative coefficients.
theorem triple_product (a b w : Int) :
    (a*b).tmod (2^53) * w + ((a*b).tdiv (2^53) * w) * 2^53 = a*b*w := by
  have := congrArg (· * w) (Int.tmod_add_tdiv_mul (a*b) (2^53))
  grind

-- Even allowing 1024 signed contributions per coordinate to the same
-- digit, one partial sum plus a carry of the same size fits in i128.
theorem digit_budget (xs : List Int) (count : xs.length ≤ 1024 * 2^64)
    (small : ∀ x ∈ xs, x.natAbs < 2^20) (carry : Int) (bounded : carry.natAbs ≤ 2^94) :
    (xs.sum + carry).natAbs < 2^127 := by
  have bound (ys : List Int) (ok : ∀ y ∈ ys, y.natAbs < 2^20) :
      ys.sum.natAbs ≤ ys.length * 2^20 := by
    induction ys with
    | nil => decide
    | cons y ys ih =>
      obtain ⟨hy, rest⟩ := List.forall_mem_cons.mp ok
      have := ih rest
      rw [List.sum_cons, List.length_cons]
      have := Int.natAbs_add_le y ys.sum
      omega
  have := bound xs small
  have := Int.natAbs_add_le xs.sum carry
  omega

-- The final slot, unlike a low digit, may be signed and exceed the
-- radix. It is the last parameter of eval and not a member of ds.
def eval : List Int → Int → Int
  | [], top => top
  | d :: ds, top => d + radix * eval ds top

def sweep (q : Int → Int) : List Int → Int → Int → List Int × Int
  | [], top, carry => ([], top + carry)
  | d :: ds, top, carry =>
    let v := d + carry
    let rest := sweep q ds top (q v)
    ((v - radix * q v) :: rest.1, rest.2)

theorem carry_value (q : Int → Int) (ds : List Int) (top carry : Int) :
    let result := sweep q ds top carry
    eval result.1 result.2 = eval ds top + carry := by
  induction ds generalizing carry with
  | nil => rfl
  | cons d ds ih =>
    simp only [sweep, eval, ih]
    unfold radix
    omega

def compact := sweep (fun v => v.tdiv radix)
def normalize := sweep (· / radix)

theorem compact_digit (d carry : Int) (ds : List Int) (top : Int) :
    (compact (d :: ds) top carry).1 =
    (d+carry).tmod radix :: (compact ds top ((d+carry).tdiv radix)).1 := by
  rw [Int.tmod_def]
  rfl

theorem scaled_digits (ds : List Int) (top w : Int) :
    eval (ds.map (· * w)) (top*w) = eval ds top * w := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    rw [List.map_cons, eval, eval, ih]
    grind

theorem scaled_partial (ds : List Int) (top w : Int) :
    let part := compact ds top 0
    eval (part.1.map (· * w)) (part.2 * w) = eval ds top * w := by
  dsimp only
  rw [scaled_digits]
  unfold compact
  rw [carry_value, Int.add_zero]

def Canonical (ds : List Int) := ∀ d ∈ ds, 0 ≤ d ∧ d < radix

theorem normalized_low (ds : List Int) (top carry : Int) :
    Canonical (normalize ds top carry).1 := by
  unfold normalize
  induction ds generalizing carry with
  | nil => simp [sweep, Canonical]
  | cons d ds ih =>
    rw [sweep]
    refine List.forall_mem_cons.mpr ⟨?_, ih _⟩
    rw [← Int.emod_def]
    exact ⟨Int.emod_nonneg _ (by decide), Int.emod_lt_of_pos _ (by decide)⟩

theorem signed_top {ds : List Int} (ok : Canonical ds) (top : Int) :
    (eval ds top < 0 ↔ top < 0) ∧
    (eval ds top = 0 ↔ top = 0 ∧ ∀ d ∈ ds, d = 0) := by
  induction ds with
  | nil => simp [eval]
  | cons d ds ih =>
    obtain ⟨hd, rest⟩ := List.forall_mem_cons.mp ok
    have := ih rest
    rw [eval, List.forall_mem_cons]
    unfold radix at hd ⊢
    grind

theorem exact_ceiling (ds : List Int) (top : Int) :
    let result := normalize ds top 0
    0 < eval ds top ↔ 0 ≤ result.2 ∧ (result.2 ≠ 0 ∨ ∃ d ∈ result.1, d ≠ 0) := by
  have signs := signed_top (normalized_low ds top 0) (normalize ds top 0).2
  have value : eval (normalize ds top 0).1 (normalize ds top 0).2 = eval ds top := by
    rw [normalize, carry_value, Int.add_zero]
  rw [value] at signs
  grind

-- The visible window includes a half-unit bit. Bits below it are
-- summarized by one sticky flag, *including* after cancellation.
def round (q tail half : Int) (sticky : Bool) :=
  if half < tail ∨ (tail = half ∧ (q % 2 ≠ 0 ∨ sticky)) then q + 1 else q

theorem sticky_window (q tail half low unit : Int) (pos : 0 < unit)
    (lo : 0 ≤ low) (hi : low < unit) :
    round q tail half (decide (low ≠ 0)) =
    round q (tail*unit + low) (half*unit) false := by
  have below : tail < half → tail*unit + low < half*unit := by
    intro lt
    have := Int.mul_le_mul_of_nonneg_right (show tail+1 ≤ half by omega) (Int.le_of_lt pos)
    rw [Int.add_mul, Int.one_mul] at this
    omega
  have above : half < tail → half*unit < tail*unit + low := by
    intro lt
    have := Int.mul_lt_mul_of_pos_right lt pos
    omega
  simp only [round, decide_eq_true_eq, Bool.false_eq_true]
  split <;> split <;> grind

theorem round_even (q tail half : Int) (nonneg : 0 ≤ tail) (bound : tail < 2*half) :
    let r := round q tail half false
    let error := (r-q)*(2*half) - tail;
    -half ≤ error ∧ error ≤ half ∧ ((error = half ∨ error = -half) → r % 2 = 0) := by
  simp only [round, Bool.false_eq_true, or_false]
  split
  · rw [show q+1-q = 1 by omega, Int.one_mul]
    omega
  · rw [Int.sub_self, Int.zero_mul]
    omega

end ProductDigits
