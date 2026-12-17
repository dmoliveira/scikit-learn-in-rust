import ScoreSpread

namespace DeviationRound

-- A nonnegative grid with p explicit fraction bits, in least units.
-- There is no upper exponent here: we prove a separate magnitude bound.
def Fits (p x : Nat) := ∃ m e : Nat, m < 2^(p+1) ∧ x = m * 2^e

def shift (p v : Nat) := v.log2 / 2 - p
def step (p v : Nat) := 2 ^ shift p v
def lower (p v : Nat) := Nat.sqrt (v / (step p v)^2)

-- The exact squared quantity to round is a/n². Only use the floored
-- quotient v to locate the neighbors. Compare at the original precision.
def edge (q d n : Nat) := ((2*q+1)*d*n)^2
def pick (q d n a : Nat) :=
  if edge q d n < 4*a ∨ (edge q d n = 4*a ∧ q%2 = 1) then q+1 else q
def rounded (p n a : Nat) :=
  let v := a / n^2
  pick (lower p v) (step p v) n a * step p v

variable {p n a v q d z : Nat}

theorem root (p v : Nat) :
    (lower p v * step p v)^2 ≤ v ∧ v < ((lower p v + 1) * step p v)^2 := by
  have pos : 0 < (step p v)^2 := Nat.pow_pos (Nat.two_pow_pos _)
  rw [Nat.mul_pow, Nat.mul_pow, ← Nat.le_div_iff_mul_le pos, ← Nat.div_lt_iff_lt_mul pos,
    Nat.pow_two (lower p v), Nat.pow_two (lower p v+1)]
  exact ⟨Nat.sqrt_le _, Nat.lt_succ_sqrt _⟩

theorem bracket (p a : Nat) (pos : 0 < n) :
    let v := a / n^2
    (lower p v * step p v * n)^2 ≤ a ∧ a < ((lower p v+1) * step p v * n)^2 := by
  intro v
  have den : 0 < n^2 := Nat.pow_pos pos
  rw [Nat.mul_pow _ n, Nat.mul_pow _ n, ← Nat.le_div_iff_mul_le den, ← Nat.div_lt_iff_lt_mul den]
  exact root p v

theorem digits (p v : Nat) :
    lower p v < 2^(p+1) ∧ (0 < shift p v → 2^p ≤ lower p v) := by
  obtain ⟨lo, hi⟩ := root p v
  have bound : v < (2^(p+1)*step p v)^2 := by
    rw [step, ← Nat.pow_add, ← Nat.pow_mul]
    apply Nat.lt_of_lt_of_le Nat.lt_log2_self
    apply Nat.pow_le_pow_right (by decide)
    unfold shift
    omega
  refine ⟨Nat.lt_of_mul_lt_mul_right ((Nat.pow_lt_pow_iff_left (by decide : 2 ≠ 0)).mp
    (Nat.lt_of_le_of_lt lo bound)), fun big => ?_⟩
  have nz : v ≠ 0 := by
    intro h
    simp [h, shift] at big
  have base : (2^p * step p v)^2 ≤ v := by
    rw [step, ← Nat.pow_add, ← Nat.pow_mul, ← Nat.le_log2 nz]
    unfold shift at big ⊢
    omega
  exact Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_right
    ((Nat.pow_lt_pow_iff_left (by decide : 2 ≠ 0)).mp (Nat.lt_of_le_of_lt base hi)))

theorem neighbors (p v : Nat) :
    Fits p (lower p v * step p v) ∧ Fits p ((lower p v + 1) * step p v) := by
  have small := (digits p v).1
  refine ⟨⟨_, _, small, rfl⟩, ?_⟩
  by_cases carry : lower p v + 1 = 2^(p+1)
  · refine ⟨2^p, shift p v + 1, Nat.pow_lt_pow_right (by decide) (by omega), ?_⟩
    rw [carry, step, Nat.pow_succ, Nat.pow_succ]
    ac_rfl
  exact ⟨lower p v + 1, shift p v, by omega, rfl⟩

-- Even at a power of two, no competitor with a finer spacing can
-- intervene between the two neighbors selected by the integer root.
theorem adjacent (hz : Fits p z) (v : Nat) :
    z ≤ lower p v * step p v ∨ (lower p v + 1) * step p v ≤ z := by
  obtain ⟨m, e, small, rfl⟩ := hz
  by_cases wide : shift p v ≤ e
  · obtain ⟨k,hk⟩ := Nat.pow_dvd_pow 2 wide
    rw [hk, Nat.mul_left_comm m]
    unfold step
    rw [Nat.mul_comm (lower p v), Nat.mul_comm (lower p v + 1)]
    rcases Nat.lt_or_ge (lower p v) (m*k) with h | h
    · exact .inr (Nat.mul_le_mul_left _ h)
    · exact .inl (Nat.mul_le_mul_left _ h)
  left
  have base := (digits p v).2 (by omega)
  have bound : 2^(p+1) * 2^e ≤ 2^p * step p v := by
    rw [step, ← Nat.pow_add, ← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  exact Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_of_lt small))
    (Nat.le_trans bound (Nat.mul_le_mul_right _ base))

theorem choice (q d n a : Nat) :
    (pick q d n a = q ∧ 4*a ≤ edge q d n ∧ (4*a = edge q d n → q%2 = 0)) ∨
    (pick q d n a = q+1 ∧ edge q d n ≤ 4*a ∧ (4*a = edge q d n → (q+1)%2 = 0)) := by
  unfold pick
  split <;> omega

theorem representable (p n a : Nat) : Fits p (rounded p n a) := by
  let v := a / n^2
  unfold rounded
  dsimp only
  rcases choice (lower p v) (step p v) n a with h | h
  · rw [h.1]; exact (neighbors ..).1
  · rw [h.1]; exact (neighbors ..).2

private theorem twice (x n : Nat) : ((x+x)*n)^2 = 4*(x*n)^2 := by
  rw [← Nat.two_mul, Nat.mul_assoc, Nat.mul_pow]

private theorem inc {x y : Nat} (lt : x < y) (pos : 0 < n) :
    (x*n)^2 < (y*n)^2 :=
  Nat.pow_lt_pow_left (Nat.mul_lt_mul_of_pos_right lt pos) (by decide)

-- Squared midpoints characterize distance to a nonnegative square root
-- without requiring a real-number implementation or a rounded sqrt.
-- Compared with every other representable magnitude, the chosen answer
-- is on the nearer side of their midpoint, including the tie policy.
def Nearest (n a y z : Nat) :=
  (z < y → ((z+y)*n)^2 ≤ 4*a) ∧ (y < z → 4*a ≤ ((y+z)*n)^2)

theorem closest (pos : 0 < n) (a : Nat) (hz : Fits p z) :
    Nearest n a (rounded p n a) z := by
  let v := a / n^2
  let l := lower p v
  let s := step p v
  let x := l*s
  let y := (l+1)*s
  have mid : edge l s n = ((x+y)*n)^2 := by
    unfold edge x y
    rw [show 2*l+1 = l+(l+1) by omega, Nat.add_mul]
  have side : z ≤ x ∨ y ≤ z := adjacent hz v
  have low : ((x+x)*n)^2 ≤ 4*a := by
    rw [twice]
    exact Nat.mul_le_mul_left _ (bracket p a pos).1
  have high : 4*a < ((y+y)*n)^2 := by
    rw [twice]
    exact Nat.mul_lt_mul_of_pos_left (bracket p a pos).2 (by decide)
  change Nearest n a (pick l s n a*s) z
  rcases choice l s n a with ⟨h,lt,_⟩ | ⟨h,lt,_⟩
  · rw [h]
    change Nearest n a x z
    constructor
    · intro below
      exact Nat.le_trans (Nat.le_of_lt (inc (by omega : z+x < x+x) pos)) low
    · intro above
      rw [mid] at lt
      exact Nat.le_trans lt (Nat.pow_le_pow_left (Nat.mul_le_mul_right _ (by omega)) _)
  · rw [h]
    change Nearest n a y z
    constructor
    · intro below
      rw [mid] at lt
      exact Nat.le_trans (Nat.pow_le_pow_left (Nat.mul_le_mul_right _ (by omega)) _) lt
    · intro above
      exact Nat.le_of_lt (Nat.lt_trans high (inc (by omega) pos))

theorem midpoint (p n a : Nat) :
    let v := a / n^2
    let d := step p v
    4*a = edge (lower p v) d n → (rounded p n a / d) % 2 = 0 := by
  intro v d tie
  change pick (lower p v) d n a * d / d % 2 = 0
  rw [Nat.mul_div_cancel _ (show 0 < d from Nat.two_pow_pos _)]
  rcases choice (lower p v) d n a with h | h <;> rw [h.1] <;> exact h.2.2 tie

theorem bounded (pos : 0 < n) (hz : Fits p z) (limit : a ≤ (n*z)^2) :
    rounded p n a ≤ z := by
  apply Nat.le_of_not_gt
  intro gt
  have le := (closest pos a hz).1 gt
  have lt := inc (by omega : z+z < z+rounded p n a) pos
  rw [twice, Nat.mul_comm z n] at lt
  omega

open ScoreSpread RankBits

theorem finite_grid (w : Bits) : Fits 52 (units w) := by
  unfold units
  dsimp only
  split
  · exact ⟨w.toNat % 2^52, 0, by omega, by simp⟩
  · exact ⟨2^52 + w.toNat % 2^52, _, by omega, rfl⟩

def deviation (xs : List Int) := rounded 52 xs.length (spread xs).toNat

theorem finite_report (xs : List Int) (nonempty : xs ≠ []) {limit : Nat}
    (fits : Fits 52 limit) (valid : ∀ x ∈ xs, x*x ≤ (limit : Int)*limit) :
    Fits 52 (deviation xs) ∧ deviation xs ≤ limit ∧
      ∀ w : Bits, Nearest xs.length (spread xs).toNat (deviation xs) (units w) := by
  have pos := List.length_pos_iff.mpr nonempty
  exact ⟨representable .., bounded pos fits (ScoreSpread.bounded valid),
    fun w => closest pos _ (finite_grid w)⟩

def largest : Nat := (2^53-1)*2^2045

set_option exponentiation.threshold 2045 in
theorem magnitude_bound {w : Bits} (ok : finite w) :
    signedUnits w * signedUnits w ≤ (largest : Int) * largest := by
  have small : (exponent w).toNat < 2047 := by
    have h := (finite_iff w).mp ok
    simp only [ne_eq, ← BitVec.toNat_inj] at h
    change (exponent w).toNat ≠ 2047 at h
    rw [exponent_nat] at h ⊢
    omega
  have le : units w ≤ largest := by
    unfold units largest
    dsimp only
    split
    · exact Nat.le_trans (by omega : w.toNat % 2^52 ≤ 2^53-1)
        (Nat.le_mul_of_pos_right _ (Nat.two_pow_pos _))
    · exact Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))
  have sq := Int.mul_self_le_mul_self (Int.natCast_nonneg _) (Int.ofNat_le.mpr le)
  unfold signedUnits
  split <;> simpa only [Int.neg_mul_neg] using sq

theorem captured (words : List Bits) (nonempty : words ≠ []) (ok : ∀ w ∈ words, finite w) :
    let xs := words.map signedUnits
    Fits 52 (deviation xs) ∧ deviation xs ≤ largest ∧
      ∀ w : Bits, Nearest xs.length (spread xs).toNat (deviation xs) (units w) := by
  have fits : Fits 52 largest := ⟨2^53-1, 2045, by decide, rfl⟩
  exact finite_report _ (by simp [nonempty]) fits
    (List.forall_mem_map.mpr fun w hw => magnitude_bound (ok w hw))

end DeviationRound
