import KnotCurve
import FoldMeans

namespace CutoffGrid

open KnotCurve

-- Integer threshold counts request d+1 locations. The nearly-constant
-- guard uses the magnitude of the *upper* endpoint, not the larger
-- magnitude or the first element. The test itself is modeled exactly.
def Admitted (absTol relTol lo hi : Rat) :=
  absTol + relTol * hi.abs < hi - lo

variable {a r l h lo hi : Rat} {d i j : Nat}

theorem increasing (ok : Admitted a r l h) (ha : 0 ≤ a) (hr : 0 ≤ r) : l < h := by
  have := Rat.mul_nonneg hr (Rat.abs_nonneg (x := h))
  unfold Admitted at ok
  grind

-- The common grid includes every fold's entire range. Widening a
-- nonconstant fold cannot trip the guard, even across zero.
theorem envelope (ok : Admitted a r l h) (small : 0 ≤ r) (large : r ≤ 1)
    (left : lo ≤ l) (right : h ≤ hi) : Admitted a r lo hi := by
  have gap : hi.abs - h.abs ≤ hi - h := by
    rcases Rat.le_total (a := 0) (b := h) with p | p
    · rw [Rat.abs_of_nonneg p, Rat.abs_of_nonneg (Rat.le_trans p right)]
      exact Rat.le_refl
    rw [Rat.abs_of_nonpos p]
    rcases Rat.le_total (a := 0) (b := hi) with q | q
    · rw [Rat.abs_of_nonneg q]; grind
    · rw [Rat.abs_of_nonpos q]; grind
  have := Rat.mul_le_mul_of_nonneg_left gap small
  have := Rat.mul_le_mul_of_nonneg_right large (show 0 ≤ hi-h by grind)
  unfold Admitted at *
  grind

def tick (l h : Rat) (d i : Nat) := l + i*((h-l)/d)
def grid (round : Rat → Rat) (l h : Rat) (d : Nat) :=
  (List.range (d+1)).map fun i => round (tick l h d i)

theorem weighted (l h : Rat) (steps : 0 < d) (i : Nat) :
    tick l h d i = (((d : Rat)-i)*l + i*h)/d := by
  have := Rat.mul_inv_cancel (d : Rat) (Rat.ne_of_gt (Rat.natCast_pos.mpr steps))
  simp only [tick, Rat.div_def]
  grind

theorem tick_ends (l h : Rat) (steps : 0 < d) :
    tick l h d 0 = l ∧ tick l h d d = h := by
  have nz := Rat.ne_of_gt (Rat.natCast_pos.mpr steps)
  have eq := Rat.div_mul_cancel (a := h-l) nz
  unfold tick
  simp
  grind

theorem tick_lt (order : l < h) (steps : 0 < d) (ij : i < j) :
    tick l h d i < tick l h d j := by
  have diff : 0 < (h-l)/d :=
    Rat.mul_pos (by grind) (Rat.inv_pos.mpr (Rat.natCast_pos.mpr steps))
  have := Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr ij) diff
  unfold tick
  grind

theorem exact_order (order : l < h) (steps : 0 < d) :
    (grid id l h d).Pairwise (· < ·) := by
  rw [grid, List.pairwise_map]
  exact List.pairwise_lt_range.imp (tick_lt order steps)

variable {round : Rat → Rat}
def Monotone (f : Rat → Rat) := ∀ x y, x ≤ y → f x ≤ f y

-- A single monotone final rounding preserves the endpoints and order
-- but may repeat locations. The ordinary NumPy path is checked separately.
theorem rounded_grid (order : l < h) (steps : 0 < d) (mono : Monotone round)
    (first : round l = l) (last : round h = h) :
    let xs := grid round l h d
    xs.length = d+1 ∧ xs.head? = some l ∧ xs.getLast? = some h ∧ xs.Pairwise (· ≤ ·) := by
  obtain ⟨left, right⟩ := tick_ends l h steps
  simp only [grid, List.length_map, List.length_range, List.head?_map, List.head?_range,
    List.getLast?_map, List.getLast?_range, Nat.add_sub_cancel, List.pairwise_map]
  refine ⟨trivial, by simp [left, first], by simp [right, last], ?_⟩
  exact List.pairwise_lt_range.imp (fun lt => mono _ _ (Rat.le_of_lt (tick_lt order steps lt)))

theorem collapsed (order : l < h) (steps : 0 < d) (mono : Monotone round)
    (ij : i < j) (same : round (tick l h d i) = round (tick l h d j))
    (k : Nat) (start : i ≤ k) (stop : k ≤ j) :
    round (tick l h d k) = round (tick l h d i) := by
  by_cases left : i = k
  · rw [left]
  by_cases right : k = j
  · rw [right, same]
  have := mono _ _ (Rat.le_of_lt (tick_lt order steps (show i < k by omega)))
  have := mono _ _ (Rat.le_of_lt (tick_lt order steps (show k < j by omega)))
  grind

-- A pure score depends on the location alone, unlike arbitrary
-- callback returns. Repeated coordinates are therefore safe here.
def table (scores : Rat → Rat) (xs : List Rat) :=
  xs.map fun x => (x, scores x)

theorem aligned {xs : List Rat} (order : xs.Pairwise (· ≤ ·)) (score : Rat → Rat) :
    xs.map (fun q => read q (table score xs)) = xs.map score := by
  have sorted : Ordered (table score xs) := by
    simpa [Ordered, table, List.pairwise_map] using order
  have same : Consistent (table score xs) := by
    simp only [Consistent, table, List.forall_mem_map]
    grind
  apply List.map_congr_left
  intro x hx
  exact (replay_iff sorted).mpr same (x, score x) (List.mem_map_of_mem hx)

structure Curve where
  first : Point
  rest : List Point
  sorted : Ordered (first :: rest)

def Curve.points (f : Curve) := f.first :: f.rest
def Curve.last (f : Curve) := f.points.getLast (by simp [points])
def Curve.score (f : Curve) (q : Rat) := read q f.points
def mean (fs : List Curve) (q : Rat) := FoldMeans.mean (fs.map (·.score q))

-- The lowest common threshold is a left extension or hits the first
-- knot. The latter requires agreement at repeated first locations.
theorem low_score (f : Curve) (low : lo ≤ f.first.1) (same : Consistent f.points) :
    f.score lo = f.first.2 := by
  by_cases eq : lo = f.first.1
  · subst lo
    exact (replay_iff f.sorted).mpr same _ List.mem_cons_self
  exact left_extension f.sorted (Rat.lt_of_le_of_ne low eq)

theorem high_score (f : Curve) (high : f.last.1 ≤ hi) : f.score hi = f.last.2 := by
  have atEnd : f.points.getLast? = some f.last := List.getLast?_eq_some_getLast _
  obtain ⟨pre, eq⟩ := List.getLast?_eq_some_iff.mp atEnd
  have sorted : Ordered f.points := f.sorted
  rw [Curve.score, eq]
  exact right_extension (eq ▸ sorted) high

theorem outer_scores (fs : List Curve)
    (span : ∀ f ∈ fs, lo ≤ f.first.1 ∧ f.last.1 ≤ hi ∧ Consistent f.points) :
    mean fs lo = FoldMeans.mean (fs.map fun f => f.first.2) ∧
    mean fs hi = FoldMeans.mean (fs.map fun f => f.last.2) := by
  constructor <;> apply congrArg FoldMeans.mean <;> apply List.map_congr_left
  · intro f hf
    exact low_score f (span f hf).1 (span f hf).2.2
  · intro f hf
    exact high_score f (span f hf).2.1

theorem bounded (fs : List Curve) (q : Rat) (n : 0 < fs.length)
    (ok : ∀ f ∈ fs, ∀ p ∈ f.points, lo ≤ p.2 ∧ p.2 ≤ hi) :
    lo ≤ mean fs q ∧ mean fs q ≤ hi := by
  apply FoldMeans.mean_interval _ _ _ (by simpa using n)
  rw [List.forall_mem_map]
  intro f hf
  exact read_bounds q f.sorted (ok f hf)

-- Use the rank of the *reported* means. This permits rounding ties
-- without assuming that rounding preserves strict order.
theorem first_winner (fs : List Curve) (cuts : Nat → Rat) (rank : List Rat → Int)
    (n : Nat) (pos : 0 < n) :
    let fast := fun i => rank (fs.map (·.score (cuts i)))
    let slow := fun i => rank (fs.map fun f => scan (cuts i) f.first f.rest)
    let best := Selection.bestIndex fast n
    best < n ∧ ∀ i < n, slow i ≤ slow best ∧ (slow i = slow best → best ≤ i) := by
  have eq (q : Rat) (f : Curve) : f.score q = scan q f.first f.rest := read_scan _ f.sorted
  simp only [eq]
  exact Selection.best_index _ _ pos

end CutoffGrid
