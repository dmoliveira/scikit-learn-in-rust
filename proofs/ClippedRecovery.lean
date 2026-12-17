import ScaleRecovery

namespace ClippedRecovery

open ScaleRecovery (Reading)

-- The fitted multiplier and translation are independent of the query's
-- clipping bounds. Use exact rationals after choosing the units.
structure Affine where
  factor : Rat
  offset : Rat
  valid : factor ≠ 0

def raw (f : Affine) (x : Rat) := x * f.factor + f.offset
def undo (f : Affine) (z : Rat) := (z - f.offset) / f.factor

theorem affine_inverse (f : Affine) (x z : Rat) :
    undo f (raw f x) = x ∧ raw f (undo f z) = z := by
  unfold undo raw
  rw [show x * f.factor + f.offset - f.offset = x * f.factor by grind,
      Rat.mul_div_cancel f.valid, Rat.div_mul_cancel f.valid]
  grind

theorem range_map (f : Affine) (low origin : Rat) (offset : f.offset = low - origin * f.factor)
    (x : Rat) : raw f x = low + (x - origin) * f.factor := by
  unfold raw
  grind

theorem magnitude_map (f : Affine) (d : Rat) (factor : f.factor = 1 / d)
    (center : f.offset = 0) (x z : Rat) : raw f x = x / d ∧ undo f z = z * d := by
  simp [raw, undo, factor, center, Rat.div_def, Rat.one_mul, Rat.inv_inv, Rat.add_zero,
    show z - 0 = z by grind]

-- Allow a collapsed interval: two distinct bounds can round to one
-- number in the query dtype. No finite output then identifies its input.
structure Window where
  lo : Rat
  hi : Rat
  ordered : lo ≤ hi

def clip (w : Window) (a : Rat) := if a ≤ w.lo then w.lo else if w.hi ≤ a then w.hi else a

theorem in_range (w : Window) (a : Rat) : w.lo ≤ clip w a ∧ clip w a ≤ w.hi := by
  have := w.ordered
  unfold clip
  split <;> grind

theorem endpoint_tails (w : Window) (openWidth : w.lo < w.hi) (a : Rat) :
    (clip w a = w.lo ↔ a ≤ w.lo) ∧ (clip w a = w.hi ↔ w.hi ≤ a) := by
  unfold clip
  grind

theorem inside (w : Window) (z : Rat) (left : w.lo < z) (right : z < w.hi) (a : Rat) :
    clip w a = z ↔ a = z := by
  unfold clip
  grind

-- Each endpoint has two explicit explanations in input units, even
-- when the observed value came from exactly the clipping boundary.
theorem two_sources (w : Window) (f : Affine) (z : Rat) :
    (∃ x y, x ≠ y ∧ clip w (raw f x) = z ∧ clip w (raw f y) = z) ↔
      z = w.lo ∨ z = w.hi := by
  have := w.ordered
  constructor
  · rintro ⟨x, y, diff, hx, hy⟩
    have left := (affine_inverse f x z).1
    have right := (affine_inverse f y z).1
    unfold clip at hx hy
    grind
  · intro edge
    suffices ∃ a b, a ≠ b ∧ clip w a = z ∧ clip w b = z by
      obtain ⟨a, b, diff, ha, hb⟩ := this
      have ra := (affine_inverse f a a).2
      have rb := (affine_inverse f b b).2
      exact ⟨undo f a, undo f b, by grind, by rwa [ra], by rwa [rb]⟩
    rcases edge with rfl | rfl
    · exact ⟨w.lo, w.lo - 1, by unfold clip; grind⟩
    · exact ⟨w.hi, w.hi + 1, by unfold clip; grind⟩

-- A wider join can leave several candidates for the precision of the
-- supplied bounds. For a realizable value, test the endpoint images
-- themselves. This is a scalar model given the candidate windows.
theorem candidate_windows (ws : List Window) (f : Affine) (x z : Rat)
    (actual : ∃ w ∈ ws, clip w (raw f x) = z) :
    (∀ w ∈ ws, z ≠ w.lo ∧ z ≠ w.hi) ↔
      ∀ y, (∃ w ∈ ws, clip w (raw f y) = z) → y = x := by
  constructor
  · intro clear
    have unique (a : Rat) (hit : ∃ w ∈ ws, clip w (raw f a) = z) : a = undo f z := by
      obtain ⟨w, mem, eq⟩ := hit
      have := clear w mem
      have back := (affine_inverse f a z).1
      unfold clip at eq
      grind
    exact fun y hy => (unique y hy).trans (unique x actual).symm
  · intro forced w mem
    suffices ¬(z = w.lo ∨ z = w.hi) by grind
    intro edge
    obtain ⟨a, b, diff, ha, hb⟩ := (two_sources w f z).mpr edge
    exact diff ((forced a ⟨w, mem, ha⟩).trans (forced b ⟨w, mem, hb⟩).symm)

def forward (w : Window) (fit : Option Affine) (x : Reading) : Reading :=
  fit.bind fun f => x.map fun a => clip w (raw f a)

-- Outer none denotes information loss. A known gap is some none.
def recover (w : Window) (fit : Option Affine) (z : Reading) : Option Reading :=
  match fit, z with
  | none, _ => none
  | some _, none => some none
  | some f, some a => if w.lo < a ∧ a < w.hi then some (some (undo f a)) else none

theorem gap (w : Window) (fit : Option Affine) :
    recover w fit (forward w fit none) = some none ↔ fit.isSome := by
  cases fit <;> simp [recover, forward]

theorem mask (w : Window) (f : Affine) (x : Rat) :
    recover w (some f) (forward w (some f) (some x)) =
      if w.lo < raw f x ∧ raw f x < w.hi then some (some x) else none := by
  simp only [recover, forward, Option.bind_some, Option.map_some]
  have := (affine_inverse f x 0).1
  unfold clip
  grind

theorem forced_cell (w : Window) (fit : Option Affine) (x v : Reading) :
    recover w fit (forward w fit x) = some v ↔
      ∀ y, forward w fit y = forward w fit x → y = v := by
  cases fit with
  | none =>
    have lost : ¬∀ y : Reading, y = v := fun h => by
      have a := h none
      have b := h (some 0)
      grind
    simp [recover, forward, lost]
  | some f =>
    cases x with
    | none => simp [forward, recover]
    | some x =>
      rw [mask]
      have unique := candidate_windows [w] f x (clip w (raw f x)) ⟨w, by simp, rfl⟩
      simp only [List.mem_singleton, forall_eq, exists_eq_left] at unique
      have interior : (w.lo < raw f x ∧ raw f x < w.hi) ↔
          clip w (raw f x) ≠ w.lo ∧ clip w (raw f x) ≠ w.hi := by
        unfold clip
        grind
      have iff := interior.trans unique
      simp only [forward, Option.bind_some, Option.map_some, Option.forall, Option.map_none,
        reduceCtorEq, false_implies, true_and, Option.some.injEq]
      split
      · rename_i valid
        have forced := iff.mp valid
        exact ⟨fun eq y same => (congrArg some (forced y same)).trans (Option.some.inj eq),
          fun agree => congrArg some (agree x rfl)⟩
      · rename_i lost
        refine ⟨by simp, fun agree => (lost (iff.mpr fun y same => ?_)).elim⟩
        exact Option.some.inj ((agree y same).trans (agree x rfl).symm)

open BranchLayout

variable {I : Type} [DecidableEq I]

def row (w : Window) (fits : I → Option Affine) (ids : List I) (x : I → Reading) :=
  ids.map fun i => forward w (fits i) (x i)

-- A matching row cannot change a reported field. Conversely, any
-- alternative at that field gives a whole matching row by substitution.
theorem forced_slice {w : Window} {fits : I → Option Affine} {ids : List I} {x : I → Reading}
    {ws : List Nat} {blocks : Blocks Reading} {b j : Nat} {i : I}
    (layout : widths blocks = ws) (found : blocks[b]? = some (row w fits ids x))
    (hit : ids[j]? = some i) (v : Reading) :
    ((portion ws b blocks.flatten)[j]?.bind (recover w (fits i))) = some v ↔
      ∀ y, row w fits ids y = row w fits ids x → y i = v := by
  rw [fitted_slice layout found, row, List.getElem?_map, hit]
  change recover w (fits i) (forward w (fits i) (x i)) = some v ↔ _
  rw [forced_cell]
  simp only [row, List.map_eq_map_iff]
  constructor
  · exact fun forced y same => forced (y i) (same i (List.mem_of_getElem? hit))
  · intro forced a same
    let y := fun k => if k = i then a else x k
    have eq : ∀ k ∈ ids, forward w (fits k) (y k) = forward w (fits k) (x k) := by
      intro k _
      by_cases h : k = i <;> simp [y, h, same]
    simpa [y] using forced y eq

end ClippedRecovery
