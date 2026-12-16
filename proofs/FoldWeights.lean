import FoldMeans
import IndexedTraining
import Voting

namespace FoldWeights

-- Exact arithmetic after the ordered gather. Each use of a unit below
-- concerns just one side of one split. The training unit carries the sign
-- of the nonzero weights, whereas validation uses a positive magnitude.
private theorem scale_sum (xs : List Rat) (s : Rat) :
    (xs.map (· * s)).sum = xs.sum * s := by
  induction xs with
  | nil => simp
  | cons x xs ih => rw [List.map_cons, List.sum_cons, ih, List.sum_cons, Rat.add_mul]

def normalize (raw : List Rat) (unit : Rat) :=
  let scaled := raw.map (· / unit)
  scaled.map (· * (raw.length / scaled.sum))

theorem training_weights (raw : List Rat) {unit : Rat} (hu : unit ≠ 0) (mass : raw.sum ≠ 0) :
    normalize raw unit = raw.map (· * (raw.length / raw.sum)) := by
  let scaled := raw.map (· / unit)
  have restore : scaled.sum * unit = raw.sum := by
    rw [← scale_sum]
    simp [scaled, Function.comp_def, Rat.div_mul_cancel hu]
  have nonzero : scaled.sum ≠ 0 := by
    intro eq
    rw [eq, Rat.zero_mul] at restore
    exact mass restore.symm
  have factor : (raw.length : Rat) / scaled.sum = (raw.length : Rat) / raw.sum * unit := by
    rw [← Rat.mul_div_cancel (a := (raw.length : Rat) / raw.sum * unit) nonzero,
      Rat.mul_assoc, Rat.mul_comm unit, restore, Rat.div_mul_cancel mass]
  change scaled.map (· * (raw.length / scaled.sum)) = _
  rw [factor, List.map_map]
  apply List.map_congr_left
  intro v _
  simp only [Function.comp_def]
  rw [Rat.mul_comm _ unit, ← Rat.mul_assoc, Rat.div_mul_cancel hu]

theorem training_mass (raw : List Rat) {unit : Rat} (hu : unit ≠ 0) (mass : raw.sum ≠ 0) :
    (normalize raw unit).length = raw.length ∧ (normalize raw unit).sum = raw.length := by
  rw [training_weights raw hu mass, List.length_map, scale_sum, Rat.mul_comm, Rat.div_mul_cancel mass]
  exact ⟨rfl, rfl⟩

-- The anchor search has a hit even if arbitrarily many rows are masked.
def anchor (ws : List Rat) := ws.findIdx (fun v => decide (1 / 2 ≤ v))
def active (ws : List Rat) (k : Nat) := decide (0 < (ws[k]?).getD 0)

theorem anchor_hit (ws : List Rat) (nz : 0 < ws.length) (one : ws.sum = ws.length) :
    anchor ws < ws.length ∧ active ws (anchor ws) := by
  have found : anchor ws < ws.length := by
    apply List.findIdx_lt_length.mpr
    apply Classical.byContradiction
    intro no
    have upper (ys : List Rat) (all : ∀ x ∈ ys, ¬ (1:Rat)/2 ≤ x) :
        ys.sum + ys.sum ≤ ys.length := by
      induction ys with
      | nil => simp [Rat.zero_add]
      | cons x ys ih =>
        obtain ⟨hx, rest⟩ := List.forall_mem_cons.mp all
        specialize ih rest
        rw [List.sum_cons, List.length_cons, Rat.natCast_add, Rat.natCast_ofNat]
        have half := Rat.div_mul_cancel (a := (1:Rat)) (b := 2) (by decide)
        grind
    have small := upper ws (fun x hx ge => no ⟨x,hx,decide_eq_true ge⟩)
    have pos := Rat.natCast_pos.mpr nz
    grind
  have ge : 1 / 2 ≤ ws[anchor ws] := of_decide_eq_true (List.findIdx_getElem (w := found))
  refine ⟨found, ?_⟩
  simp only [active, List.getElem?_eq_getElem found, Option.getD_some, decide_eq_true_eq]
  have half := Rat.div_mul_cancel (a := (1:Rat)) (b := 2) (by decide)
  grind

open IndexedTraining

-- Discharge both the range and activity hypotheses of stored_anchor using
-- the actual two-stage normalization, not an externally chosen row.
theorem centered_entry {V : Type} (x : Nat → Row V) (ids : List Nat) (j : Nat)
    (ordered : ∀ i ∈ ids, (x i).Pairwise (fun a b => a.1 < b.1))
    (w : Nat → Rat) {unit : Rat} (hu : unit ≠ 0) (mass : (ids.map w).sum ≠ 0)
    (full : complete ids.length ((scatter x ids j).map Prod.fst)
      (active (normalize (ids.map w) unit))) :
    let k := anchor (normalize (ids.map w) unit)
    ∃ i v, ids[k]? = some i ∧ (k,v) ∈ scatter x ids j ∧ (j,v) ∈ x i := by
  intro k
  obtain ⟨size, total⟩ := training_mass _ hu mass
  have pos : 0 < (ids.map w).length := by
    cases ids <;> simp_all
  obtain ⟨bound, on⟩ := anchor_hit (normalize (ids.map w) unit) (by rwa [size]) (by rwa [size])
  rw [size, List.length_map] at bound
  obtain ⟨v, mem, entry⟩ := stored_anchor x ids j k _ ordered full bound on
  exact ⟨ids[k], v, List.getElem?_eq_getElem bound, mem, entry⟩

open Voting

-- A pair holds a row's sum of squared residuals and its original weight.
-- No prediction on a zero-weight row is needed in either sum.
abbrev Errors := List (Rat × Rat)
def contributing (rows : Errors) := rows.filter (fun p => decide (p.2 ≠ 0))

theorem zero_rows (rows : Errors) :
    total (contributing rows) = total rows ∧ numerator (contributing rows) = numerator rows := by
  induction rows with
  | nil => exact ⟨rfl,rfl⟩
  | cons p ps ih =>
    by_cases zero : p.2 = 0 <;>
      simp [contributing, total, numerator, zero, Rat.zero_add] at ih ⊢ <;> grind

def relative (rows : Errors) (unit : Rat) :=
  (contributing rows).map (fun p => (p.1, p.2.abs / unit))

def masses (rows : Errors) (unit : Rat) := rows.map (fun p => p.2.abs / unit)

-- The shared denominator pass visits even the zero rows. Any attained
-- positive unit (in particular the maximum magnitude) contributes one.
theorem validation_mass (rows : Errors) {unit : Rat} (hu : 0 < unit)
    (hit : ∃ p ∈ rows, p.2.abs = unit) :
    (masses rows unit).sum = total (relative rows unit) ∧ 1 ≤ (masses rows unit).sum := by
  constructor
  · clear hit
    induction rows with
    | nil => rfl
    | cons p ps ih =>
      by_cases zero : p.2 = 0 <;>
        simp [masses, relative, contributing, total, zero, Rat.abs_zero, Rat.div_def,
          Rat.zero_add] at ih ⊢ <;> rw [ih]
  · have lower (xs : List Rat) (h : ∀ x ∈ xs, 0 ≤ x) :
        0 ≤ xs.sum ∧ ∀ x ∈ xs, x ≤ xs.sum := by
      induction xs with
      | nil => simp
      | cons x xs ih =>
        obtain ⟨hx, rest⟩ := List.forall_mem_cons.mp h
        obtain ⟨pos, lt⟩ := ih rest
        rw [List.sum_cons]
        grind
    have bound := lower (masses rows unit) (by
      intro v hv
      obtain ⟨p, _, rfl⟩ := List.mem_map.mp hv
      rw [Rat.div_def]
      exact Rat.mul_nonneg Rat.abs_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr hu)))
    obtain ⟨p, mem, eq⟩ := hit
    exact bound.2 1 (List.mem_map.mpr ⟨p, mem, by
      rw [eq, Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt hu)]⟩)

theorem validation_weights (rows : Errors) {unit : Rat} (hu : 0 < unit)
    (common : (∀ p ∈ rows, 0 ≤ p.2) ∨ (∀ p ∈ rows, p.2 ≤ 0)) :
    average (relative rows unit) = average rows := by
  have pos := Rat.inv_pos.mpr hu
  have keep : average (contributing rows) = average rows := by
    rw [average, (zero_rows rows).1, (zero_rows rows).2]
    rfl
  rw [← keep]
  rcases common with nonneg | nonpos
  · rw [← rescale_weights (contributing rows) unit⁻¹ (Rat.ne_of_gt pos)]
    apply congrArg average
    apply List.map_congr_left
    intro p hp
    rw [Rat.abs_of_nonneg (nonneg _ (List.mem_filter.mp hp).1), Rat.div_def]
  · rw [← rescale_weights (contributing rows) (-unit⁻¹) (by grind)]
    apply congrArg average
    apply List.map_congr_left
    intro p hp
    rw [Rat.abs_of_nonpos (nonpos _ (List.mem_filter.mp hp).1), Rat.div_def,
      Rat.neg_mul, Rat.mul_neg]

-- Applying the two roots separately to a residual (or to the two sides
-- before subtraction) has the same square. Assume the exact square of
-- the applied factor, without claiming that sqrt is exact on a machine.
theorem retry_square (pred y factor weight divisor : Rat) (root : factor * factor = weight) :
    let d := (pred - y) * factor
    pred * factor - y * factor = d ∧
      d * (d / divisor) = (pred - y) * (pred - y) * weight / divisor := by
  intro d
  rw [← root]
  simp only [d, Rat.div_def]
  constructor <;> grind

theorem retry_row (residuals : List Rat) (factor weight divisor : Rat)
    (root : factor * factor = weight) :
    (residuals.map fun r => r * factor * (r * factor / divisor)).sum =
      (residuals.map fun r => r*r).sum * weight / divisor := by
  induction residuals with
  | nil => simp [Rat.div_def]
  | cons r rs ih =>
    have step := (retry_square r 0 factor weight divisor root).2
    rw [show r - 0 = r by grind] at step
    rw [List.map_cons, List.sum_cons, step, ih, List.map_cons, List.sum_cons]
    simp only [Rat.div_def, Rat.add_mul]

-- Some rows contribute an undivided weighted square. Others contribute
-- their already divided shares. They must use one denominator for *all*
-- rows and responses, not separate means of the two groups.
def ordinary (rows : Errors) (retry : Rat × Rat → Bool) :=
  ((rows.filter fun p => !retry p).map fun p => p.1 * p.2)

def shares (rows : Errors) (retry : Rat × Rat → Bool) (d : Rat) :=
  (rows.filter retry).map (fun p => p.1 * p.2 / d)

theorem split_loss (rows : Errors) (retry : Rat × Rat → Bool) (d : Rat) :
    (ordinary rows retry).sum / d + (shares rows retry d).sum = numerator rows / d := by
  induction rows with
  | nil => simp [ordinary, shares, numerator, Rat.div_def, Rat.zero_add]
  | cons p ps ih =>
    cases h : retry p <;>
      simp [ordinary, shares, numerator, h, Rat.div_def] at ih ⊢ <;> grind

open FoldMeans

def reduce (p : Policy) (xs : List Rat) (d : Rat) (smaller : Bool) (high q : Rat) :=
  finish (resize (xs.foldl (add p) zero) smaller) d high q

private theorem divOne (v : Rat) : v / 1 = v := by
  simpa only [Rat.mul_one] using Rat.div_mul_cancel (a := v) (b := 1) (by decide)

theorem validation_mse (rows : Errors) (retry : Rat × Rat → Bool) {targets : Nat}
    (mass : 0 < total rows) (width : 0 < targets) (p : Policy)
    (s t : Bool) (a b c e : Rat) :
    let d := total rows * targets
    let loss := reduce p (ordinary rows retry) d s a b + reduce p (shares rows retry d) 1 t c e
    (average rows).map (· / (targets : Rat)) = some loss := by
  intro d loss
  have pos := Rat.mul_pos mass (Rat.natCast_pos.mpr width)
  have first := Rat.ne_of_gt mass
  have second := Rat.ne_of_gt (Rat.natCast_pos.mpr width)
  have denom : d ≠ 0 := Rat.ne_of_gt pos
  have eq : numerator rows / total rows / targets * d = numerator rows := by
    rw [show d = targets * total rows from Rat.mul_comm _ _, ← Rat.mul_assoc,
      Rat.div_mul_cancel second, Rat.div_mul_cancel first]
  unfold loss reduce
  rw [scaled_mass _ _ pos, scaled_mass _ _ (show (0:Rat) < 1 by decide), divOne,
    split_loss, average, ite_eq_right first, Option.map_some]
  exact congrArg some (by rw [← Rat.mul_div_cancel (a := numerator rows / total rows / targets)
    denom, eq])

-- Compose the once-per-fold mass pass with either numerator route at
-- each penalty. The reference uses the original signed weights, not
-- the scaled ones. No assumption is needed about which rows retry.
theorem holdout (rows : Errors) {unit : Rat} (hu : 0 < unit)
    (hit : ∃ p ∈ rows, p.2.abs = unit)
    (common : (∀ p ∈ rows, 0 ≤ p.2) ∨ (∀ p ∈ rows, p.2 ≤ 0))
    (retry : Rat × Rat → Bool) {targets : Nat} (width : 0 < targets)
    (p : Policy) (r s t : Bool) (a b c e f g : Rat) :
    let scaled := relative rows unit
    let d := reduce p (masses rows unit) 1 r a b * targets
    let loss := reduce p (ordinary scaled retry) d s c e + reduce p (shares scaled retry d) 1 t f g
    (average rows).map (· / (targets : Rat)) = some loss := by
  obtain ⟨eq, bound⟩ := validation_mass rows hu hit
  have pass : reduce p (masses rows unit) 1 r a b = total (relative rows unit) := by
    rw [reduce, scaled_mass _ _ (show (0:Rat) < 1 by decide), divOne, eq]
  dsimp only
  rw [pass, ← validation_weights rows hu common]
  exact validation_mse _ _ (by grind) width _ _ _ _ _ _ _

end FoldWeights
