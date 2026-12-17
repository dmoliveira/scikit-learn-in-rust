import BrierRange

namespace BrierBin

open BrierRange

-- lo is the least permitted forecast, e.g. the binary64 successor of
-- the preceding edge. The exact optimization uses this closed interval.
structure Bin where
  lo : Rat
  hi : Rat
  neg : Nat
  pos : Nat
  mass : Rat

namespace Bin

def width (q : Bin) := q.hi - q.lo
def Valid (q : Bin) := 0 ≤ q.lo ∧ 0 < q.width ∧ q.hi ≤ 1
def count (q : Bin) : Rat := q.neg + q.pos
def Support (q : Bin) := q.count*q.lo ≤ q.mass ∧ q.mass ≤ q.count*q.hi

-- Starting from all negatives at lo and all positives at hi, x is
-- the total upward move by negatives and y the downward move by positives.
def change (q : Bin) := q.mass - q.pos*q.hi - q.neg*q.lo
def left (q : Bin) := q.neg*q.width
def right (q : Bin) := q.pos*q.width
def Sums (q : Bin) (x y : Rat) :=
  0 ≤ x ∧ x ≤ q.left ∧ 0 ≤ y ∧ y ≤ q.right ∧ x-y = q.change

def needX (q : Bin) := max 0 q.change
def needY (q : Bin) := max 0 (-q.change)
def mostX (q : Bin) := min q.left (q.mass - q.count*q.lo)
def mostY (q : Bin) := min q.right (q.count*q.hi - q.mass)

structure Fits (q : Bin) (xs ys : List Rat) : Prop where
  negatives : xs.length = q.neg
  positives : ys.length = q.pos
  up : Inside q.width xs
  down : Inside q.width ys
  balance : xs.sum - ys.sum = q.change

def loss (q : Bin) (xs ys : List Rat) := cost q.lo xs + cost (1-q.hi) ys
def least (q : Bin) :=
  lower q.lo q.neg q.needX + lower (1-q.hi) q.pos q.needY
def greatest (q : Bin) :=
  upper q.lo q.width q.neg q.mostX + upper (1-q.hi) q.width q.pos q.mostY

variable {q : Bin} {x y : Rat} {xs ys : List Rat}

theorem endpoints (q : Bin) :
    q.mass - q.count*q.lo = q.change + q.right ∧
    q.count*q.hi - q.mass = q.left - q.change := by
  unfold count change left right width
  grind

theorem support_iff (q : Bin) : q.Support ↔ -q.right ≤ q.change ∧ q.change ≤ q.left := by
  have := endpoints q
  unfold Support
  grind

theorem sums (fit : q.Fits xs ys) : q.Sums xs.sum ys.sum := by
  obtain ⟨a, b⟩ := capacity fit.up
  obtain ⟨c, d⟩ := capacity fit.down
  rw [fit.negatives] at b
  rw [fit.positives] at d
  exact ⟨a, b, c, d, fit.balance⟩

-- Both label groups reach their least possible movement together, and
-- both reach their greatest possible movement together. One group is
-- stationary at the minimum and one is fully displaced at the maximum.
theorem extreme_sums (valid : q.Valid) (ok : q.Support) :
    (q.Sums q.needX q.needY ∧ (q.needX = 0 ∨ q.needY = 0)) ∧
    (q.Sums q.mostX q.mostY ∧ (q.mostX = q.left ∨ q.mostY = q.right)) := by
  have a : 0 ≤ q.left := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt valid.2.1)
  have b : 0 ≤ q.right := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt valid.2.1)
  have := (support_iff q).mp ok
  obtain ⟨above, below⟩ := endpoints q
  simp only [Sums, needX, needY, mostX, mostY, above, below, Rat.min_def, Rat.max_def]
  constructor <;> grind

theorem squeeze (ok : q.Sums x y) :
    q.Support ∧ q.needX ≤ x ∧ q.needY ≤ y ∧ x ≤ q.mostX ∧ y ≤ q.mostY ∧
      (x = q.mostX ∧ y = q.mostY ↔ x = q.left ∨ y = q.right) := by
  obtain ⟨above, below⟩ := endpoints q
  unfold Sums at ok
  simp only [support_iff, needX, needY, mostX, mostY, above, below, Rat.min_def, Rat.max_def]
  grind

theorem least_iff (valid : q.Valid) (fit : q.Fits xs ys) :
    q.least ≤ q.loss xs ys ∧
    (q.loss xs ys = q.least ↔
      (xs.sum = q.needX ∧ ∀ x ∈ xs, x = q.needX/q.neg) ∧
      (ys.sum = q.needY ∧ ∀ y ∈ ys, y = q.needY/q.pos)) := by
  obtain ⟨ok, a, b, _⟩ := squeeze (sums fit)
  have bounds := (extreme_sums valid ok).1.1
  have up := minimum valid.1 bounds.1 a
  have down := minimum (b := 1-q.hi) (by have := valid.2.2; grind) bounds.2.2.1 b
  rw [fit.negatives] at up
  rw [fit.positives] at down
  unfold least loss
  grind

private theorem saturated (good : Inside x xs) (full : xs.sum = xs.length*x) :
    interior x xs = 0 := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    obtain ⟨⟨_, bound⟩, rest⟩ := List.forall_mem_cons.mp good
    have := (capacity rest).2
    rw [List.sum_cons, List.length_cons, Rat.natCast_add] at full
    have tail := ih rest (by grind)
    have eq : a = x := by grind
    simpa [interior, List.countP_cons, eq] using tail

theorem greatest_iff (valid : q.Valid) (fit : q.Fits xs ys) :
    q.loss xs ys ≤ q.greatest ∧
    (q.loss xs ys = q.greatest ↔
      (xs.sum = q.left ∨ ys.sum = q.right) ∧ interior q.width xs + interior q.width ys ≤ 1) := by
  obtain ⟨_, _, _, a, b, both⟩ := squeeze (sums fit)
  have up := maximum valid.2.1 valid.1 fit.up a
  have down := maximum valid.2.1 (b := 1-q.hi) (by have := valid.2.2; grind) fit.down b
  rw [fit.negatives] at up
  rw [fit.positives] at down
  have neg (h : xs.sum = q.left) : interior q.width xs = 0 :=
    saturated fit.up (by rw [fit.negatives, h]; rfl)
  have pos (h : ys.sum = q.right) : interior q.width ys = 0 :=
    saturated fit.down (by rw [fit.positives, h]; rfl)
  unfold greatest loss
  grind

theorem attain_least (valid : q.Valid) (ok : q.Support) :
    let xs := share q.neg q.needX
    let ys := share q.pos q.needY
    q.Fits xs ys ∧ q.loss xs ys = q.least := by
  obtain ⟨a, b, c, d, balance⟩ := (extreme_sums valid ok).1.1
  obtain ⟨nx, vx, sx, ux⟩ := shared (n := q.neg) (w := q.width) a b
  obtain ⟨ny, vy, sy, uy⟩ := shared (n := q.pos) (w := q.width) c d
  intro xs ys
  have fit : q.Fits xs ys := ⟨nx, ny, vx, vy, by rw [sx, sy]; exact balance⟩
  exact ⟨fit, (least_iff valid fit).2.mpr ⟨⟨sx, ux⟩, sy, uy⟩⟩

theorem attain_greatest (valid : q.Valid) (ok : q.Support) :
    let xs := fill q.width q.neg q.mostX
    let ys := fill q.width q.pos q.mostY
    q.Fits xs ys ∧ q.loss xs ys = q.greatest := by
  obtain ⟨⟨a, b, c, d, balance⟩, one⟩ := (extreme_sums valid ok).2
  obtain ⟨nx, vx, sx, ux⟩ := filled (n := q.neg) valid.2.1 a b
  obtain ⟨ny, vy, sy, uy⟩ := filled (n := q.pos) valid.2.1 c d
  intro xs ys
  have fit : q.Fits xs ys := ⟨nx, ny, vx, vy, by rw [sx, sy]; exact balance⟩
  refine ⟨fit, (greatest_iff valid fit).2.mpr ⟨by rw [sx, sy]; exact one, ?_⟩⟩
  rcases one with h | h
  · have z := saturated vx (by rw [sx, nx, h]; rfl)
    rw [z, Nat.zero_add]
    exact uy
  · have z := saturated vy (by rw [sy, ny, h]; rfl)
    rw [z, Nat.add_zero]
    exact ux

-- Relate the movement representation to the actual saved fields and
-- literal squared residuals, without assumptions about the pairing.
def Forecasts (q : Bin) (ps rs : List Rat) :=
  ps.length = q.neg ∧ rs.length = q.pos ∧ ps.sum + rs.sum = q.mass ∧
    ∀ p ∈ ps ++ rs, q.lo ≤ p ∧ p ≤ q.hi

def brier (ps rs : List Rat) :=
  squares ps + (rs.map fun p => (p-1)*(p-1)).sum

def shifts (q : Bin) (ps rs : List Rat) :=
  (ps.map (fun p => p-q.lo), rs.map (fun r => q.hi-r))

private theorem translation (z : Rat) (ps : List Rat) :
    (ps.map (fun p => p-z)).sum = ps.sum - ps.length*z ∧
    (ps.map (fun p => z-p)).sum = ps.length*z - ps.sum := by
  induction ps with
  | nil => simp; grind
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Rat.natCast_add, ih.1, ih.2]
    grind

theorem forecast_iff (q : Bin) (ps rs : List Rat) :
    q.Forecasts ps rs ↔ q.Fits (q.shifts ps rs).1 (q.shifts ps rs).2 := by
  have up : Inside q.width (q.shifts ps rs).1 ↔ ∀ p ∈ ps, q.lo ≤ p ∧ p ≤ q.hi := by
    simp only [Inside, shifts, List.forall_mem_map, width]
    grind
  have down : Inside q.width (q.shifts ps rs).2 ↔ ∀ r ∈ rs, q.lo ≤ r ∧ r ≤ q.hi := by
    simp only [Inside, shifts, List.forall_mem_map, width]
    grind
  rw [Forecasts, List.forall_mem_append]
  constructor
  · rintro ⟨a, b, sum, l, r⟩
    refine ⟨by simp [shifts, a], by simp [shifts, b], up.mpr l, down.mpr r, ?_⟩
    simp only [shifts, (translation q.lo ps).1, (translation q.hi rs).2, a, b, change]
    grind
  · intro fit
    obtain ⟨a, b, left, right, sum⟩ := fit
    simp only [shifts, List.length_map] at a b
    simp only [shifts, (translation q.lo ps).1, (translation q.hi rs).2, a, b, change] at sum
    exact ⟨a, b, by grind, up.mp left, down.mp right⟩

theorem literal (q : Bin) (ps rs : List Rat) :
    brier ps rs = q.loss (q.shifts ps rs).1 (q.shifts ps rs).2 := by
  simp only [brier, squares, loss, cost, shifts, List.map_map, Function.comp_def]
  have a (p : Rat) : q.lo + (p-q.lo) = p := by grind
  have b (r : Rat) : (1-q.hi+(q.hi-r))*(1-q.hi+(q.hi-r)) = (r-1)*(r-1) := by grind
  simp only [a, b]

theorem realized (fit : q.Fits xs ys) :
    let ps := xs.map (fun x => q.lo + x)
    let rs := ys.map (fun y => q.hi - y)
    q.Forecasts ps rs ∧ brier ps rs = q.loss xs ys := by
  intro ps rs
  have undo : q.shifts ps rs = (xs, ys) := by
    have a : (fun x => q.lo + x - q.lo) = id := by funext x; simp; grind
    have b : (fun y => q.hi - (q.hi - y)) = id := by funext y; simp; grind
    simp only [ps, rs, shifts, List.map_map, Function.comp_def, a, b, List.map_id]
  rw [forecast_iff, literal, undo]
  exact ⟨fit, rfl⟩

-- The two bounds are attained for precisely the supported summaries.
-- This makes no claim about which rational values *between* them occur,
-- nor about the representability of a minimizing average in binary64.
theorem sharp (valid : q.Valid) :
    q.Support ↔
      (∃ ps rs, q.Forecasts ps rs ∧ brier ps rs = q.least) ∧
      (∃ ps rs, q.Forecasts ps rs ∧ brier ps rs = q.greatest) ∧
      ∀ ps rs, q.Forecasts ps rs → q.least ≤ brier ps rs ∧ brier ps rs ≤ q.greatest := by
  constructor
  · intro ok
    obtain ⟨low, a⟩ := attain_least valid ok
    obtain ⟨high, b⟩ := attain_greatest valid ok
    refine ⟨⟨_, _, (realized low).1, (realized low).2.trans a⟩,
      ⟨_, _, (realized high).1, (realized high).2.trans b⟩, ?_⟩
    intro ps rs actual
    have fit := (forecast_iff ..).mp actual
    rw [literal]
    exact ⟨(least_iff valid fit).1, (greatest_iff valid fit).1⟩
  · rintro ⟨⟨ps, rs, hit, _⟩, _⟩
    exact (squeeze (sums ((forecast_iff ..).mp hit))).1

-- The loader subtracts its uncertainty from required movements and
-- adds it to available movements. Given an absolute error bound on the
-- probability sum, this widens both tests in the safe direction.
def clamp (cap value : Rat) := min cap (max 0 value)

def bounds (q : Bin) (measured margin : Rat) :=
  let change := measured - q.pos*q.hi - q.neg*q.lo
  let above := measured - q.count*q.lo
  let below := q.count*q.hi - measured
  (lower q.lo q.neg (clamp q.left (change-margin)) +
     lower (1-q.hi) q.pos (clamp q.right (-change-margin)),
   upper q.lo q.width q.neg (clamp q.left (above+margin)) +
     upper (1-q.hi) q.width q.pos (clamp q.right (below+margin)))

private theorem enclose {a b cap : Rat} (lo : 0 ≤ x) (hi : x ≤ cap)
    (small : a ≤ x) (large : x ≤ b) :
    0 ≤ clamp cap a ∧ clamp cap a ≤ x ∧ x ≤ clamp cap b := by
  simp only [clamp, Rat.min_def, Rat.max_def]
  grind

theorem guarded (valid : q.Valid) (fit : q.Fits xs ys) (measured margin : Rat)
    (below : q.mass - margin ≤ measured) (above : measured ≤ q.mass + margin) :
    -margin ≤ measured - q.count*q.lo ∧ -margin ≤ q.count*q.hi - measured ∧
    (q.bounds measured margin).1 ≤ q.loss xs ys ∧
    q.loss xs ys ≤ (q.bounds measured margin).2 := by
  have support := (squeeze (sums fit)).1
  obtain ⟨a, b, c, d, eq⟩ := sums fit
  obtain ⟨l, r⟩ := endpoints q
  let delta := measured - q.pos*q.hi - q.neg*q.lo
  have err : delta - q.change = measured - q.mass := by unfold delta change; grind
  obtain ⟨ax, bx, cx⟩ := enclose a b
    (a := delta-margin) (b := measured-q.count*q.lo+margin) (by grind) (by grind)
  obtain ⟨ay, by', cy⟩ := enclose c d
    (a := -delta-margin) (b := q.count*q.hi-measured+margin) (by grind) (by grind)
  have pos : 0 ≤ 1-q.hi := by have := valid.2.2; grind
  have lx := (minimum valid.1 ax bx).1
  have ly := (minimum pos ay by').1
  have ux := (maximum valid.2.1 valid.1 fit.up cx).1
  have uy := (maximum valid.2.1 pos fit.down cy).1
  rw [fit.negatives] at lx ux
  rw [fit.positives] at ly uy
  unfold Support at support
  simp only [bounds, loss]
  unfold delta at lx ly
  grind

end Bin
end BrierBin
