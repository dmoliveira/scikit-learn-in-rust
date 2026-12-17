import LabelIdentity
import RankInterpolation

namespace KnotCurve

-- Read a piecewise-linear table of (location, value) pairs. Locations
-- may repeat and scores need not be monotone. Coordinates here are the
-- stored knots, not the grid that would result from exact spacing.
abbrev Point := Rat × Rat
def Ordered (ps : List Point) := ps.Pairwise fun a b => a.1 ≤ b.1
def Strict (ps : List Point) := ps.Pairwise fun a b => a.1 < b.1
def line (q : Rat) (a b : Point) := a.2 + (b.2-a.2)*(q-a.1)/(b.1-a.1)

variable {a b c : Point} {q lo hi : Rat} {ps : List Point}

-- A slope, a fraction, and a weighted sum give the same exact value.
-- The slope itself can overflow even when all four coordinates and
-- the answer are representable.
theorem formulas (q : Rat) (gap : a.1 < b.1) :
    let t := (q-a.1)/(b.1-a.1)
    line q a b = a.2 + ((b.2-a.2)/(b.1-a.1))*(q-a.1) ∧
    line q a b = a.2*(1-t)+b.2*t ∧
    line q a b = (a.2*(b.1-q)+b.2*(q-a.1))/(b.1-a.1) := by
  have := Rat.mul_inv_cancel (b.1-a.1) (by grind)
  simp only [line, Rat.div_def]
  grind

theorem ends (gap : a.1 < b.1) :
    line a.1 a b = a.2 ∧ line b.1 a b = b.2 := by
  rw [line, line, Rat.mul_div_cancel (show b.1-a.1 ≠ 0 by grind)]
  simp only [Rat.div_def]
  grind

theorem constant (q : Rat) (eq : a.2 = b.2) : line q a b = a.2 := by
  simp only [line, Rat.div_def, eq]
  grind

theorem fraction (gap : a.1 < b.1) (left : a.1 ≤ q) (right : q ≤ b.1) :
    let t := (q-a.1)/(b.1-a.1)
    0 ≤ t ∧ t ≤ 1 ∧ (t = 0 ↔ a.1 = q) ∧ (t = 1 ↔ b.1 = q) := by
  have pos : 0 < b.1-a.1 := by grind
  let t := (q-a.1)/(b.1-a.1)
  have eq : t * (b.1-a.1) = q-a.1 := Rat.div_mul_cancel (Rat.ne_of_gt pos)
  have below := Rat.mul_lt_mul_right (a := t) (b := 0) pos
  have above := Rat.mul_lt_mul_right (a := 1) (b := t) pos
  have zero := Rat.mul_lt_mul_right (a := 0) (b := t) pos
  have one := Rat.mul_lt_mul_right (a := t) (b := 1) pos
  grind

theorem line_bounds (gap : a.1 < b.1) (left : a.1 ≤ q) (right : q ≤ b.1)
    (l : lo ≤ a.2 ∧ a.2 ≤ hi) (r : lo ≤ b.2 ∧ b.2 ≤ hi) :
    lo ≤ line q a b ∧ line q a b ≤ hi := by
  obtain ⟨tlo, thi, _⟩ := fraction gap left right
  have rest : 0 ≤ 1 - (q-a.1)/(b.1-a.1) := by grind
  have := Rat.mul_le_mul_of_nonneg_right l.1 rest
  have := Rat.mul_le_mul_of_nonneg_right l.2 rest
  have := Rat.mul_le_mul_of_nonneg_right r.1 tlo
  have := Rat.mul_le_mul_of_nonneg_right r.2 tlo
  rw [(formulas q gap).2.1]
  grind

-- This linear specification extends the endpoints. With repetitions
-- equality advances through the entire run, but a query strictly below
-- the first location gets the very first score.
def scan (q : Rat) (a : Point) : List Point → Rat
  | [] => a.2
  | b :: tail =>
    if q < a.1 then a.2
    else if q < b.1 then line q a b
    else scan q b tail

theorem below (lt : q < a.1) (ps : List Point) : scan q a ps = a.2 := by
  cases ps <;> simp [scan, lt]

theorem skip (left : a.1 ≤ q) (right : b.1 ≤ q) (ps : List Point) :
    scan q a (b :: ps) = scan q b ps := by
  rw [scan]
  split <;> grind

theorem scan_bounds (q : Rat) (a : Point) (ps : List Point)
    (ok : ∀ p ∈ a :: ps, lo ≤ p.2 ∧ p.2 ≤ hi) :
    lo ≤ scan q a ps ∧ scan q a ps ≤ hi := by
  induction ps generalizing a with
  | nil => exact ok a List.mem_cons_self
  | cons b ps ih =>
    obtain ⟨ha, tail⟩ := List.forall_mem_cons.mp ok
    rw [scan]
    split
    · exact ha
    · split
      · exact line_bounds (by grind) (by grind) (by grind) ha (tail b List.mem_cons_self)
      · exact ih b tail

-- Binary search for the first location strictly above the query. The
-- flags give the comparisons made by the search; no separate sorting.
def flag (q : Rat) (a : Point) : Nat := if q < a.1 then 1 else 0
def upper (q : Rat) (ps : List Point) :=
  LabelIdentity.lower (ps.map (flag q)) 1 0 ps.length
def passed (q : Rat) (ps : List Point) :=
  (ps.takeWhile fun p => decide (p.1 ≤ q)).length

theorem upper_slot (q : Rat) (order : Ordered ps) : upper q ps = passed q ps := by
  have sorted : (ps.map (flag q)).Pairwise (· ≤ ·) := by
    rw [List.pairwise_map]
    refine order.imp ?_
    intro a b h
    unfold flag
    split <;> split <;> grind
  have eq : (fun p : Point => decide (flag q p < 1)) = fun p => decide (p.1 ≤ q) := by
    funext p
    unfold flag
    split <;> simp <;> grind
  have found := LabelIdentity.search_window sorted 1 0 _ (Nat.zero_le _)
    (List.takeWhile_prefix _).length_le (Nat.le_refl _)
  simpa only [upper, passed, ClassColumns.slot, List.length_map, List.takeWhile_map,
    Function.comp_def, eq] using found

def select (q : Rat) (ps : List Point) : Nat → Rat
  | 0 => (ps.head?.map Prod.snd).getD 0
  | j+1 => match ps[j]?, ps[j+1]? with
    | some l, some r => if q = l.1 then l.2 else line q l r
    | some l, none => l.2
    | none, _ => 0

def read (q : Rat) (ps : List Point) := select q ps (upper q ps)

private theorem selected (q : Rat) (a : Point) (ps : List Point) :
    select q (a :: ps) (passed q (a :: ps)) = scan q a ps := by
  induction ps generalizing a with
  | nil =>
    simp [passed, List.takeWhile_cons, scan]
    split <;> rfl
  | cons b ps ih =>
    by_cases left : a.1 ≤ q
    · by_cases right : b.1 ≤ q
      · have step : passed q (a :: b :: ps) = passed q (b :: ps) + 1 := by
          simp [passed, List.takeWhile_cons, left]
        have next : passed q (b :: ps) = passed q ps + 1 := by
          simp [passed, right]
        rw [step, skip left right, ← ih b, next]
        simp only [select, List.getElem?_cons_succ]
      · have gap : a.1 < b.1 := by grind
        have atOne : passed q (a :: b :: ps) = 1 := by
          simp [passed, left, right]
        rw [atOne, scan]
        simp only [select, List.getElem?_cons_succ, List.getElem?_cons_zero]
        have := (ends gap).1
        split <;> grind
    · have atZero : passed q (a :: b :: ps) = 0 := by
        simp [passed, left]
      rw [atZero, below (by grind)]
      rfl

theorem read_scan (q : Rat) (order : Ordered (a :: ps)) :
    read q (a :: ps) = scan q a ps := by
  rw [read, upper_slot q order, selected]

theorem read_bounds (q : Rat) (order : Ordered (a :: ps))
    (ok : ∀ p ∈ a :: ps, lo ≤ p.2 ∧ p.2 ≤ hi) :
    lo ≤ read q (a :: ps) ∧ read q (a :: ps) ≤ hi := by
  rw [read_scan q order]
  exact scan_bounds q a ps ok

theorem left_extension (order : Ordered (a :: ps)) (lt : q < a.1) :
    read q (a :: ps) = a.2 := by
  rw [read_scan q order, below lt]

variable {pre : List Point}

theorem at_suffix (order : Ordered (pre ++ a :: ps)) (left : a.1 ≤ q) :
    read q (pre ++ a :: ps) = scan q a ps := by
  induction pre with
  | nil => exact read_scan q order
  | cons p pre ih =>
    rw [List.cons_append] at order ⊢
    obtain ⟨head, tail⟩ := List.pairwise_cons.mp order
    have prior : p.1 ≤ q := Rat.le_trans (head a (by simp)) left
    rw [read_scan q order, ← ih tail]
    cases pre with
    | nil => rw [List.nil_append, read_scan q tail, skip prior left]
    | cons r pre =>
      rw [List.cons_append] at tail ⊢
      have next : r.1 ≤ q := Rat.le_trans ((List.pairwise_cons.mp tail).1 a (by simp)) left
      rw [read_scan q tail, skip prior next]

theorem right_extension (order : Ordered (pre ++ [a])) (ge : a.1 ≤ q) :
    read q (pre ++ [a]) = a.2 := by
  rw [at_suffix order ge, scan]

theorem neighbors (order : Ordered (pre ++ a :: b :: ps)) (left : a.1 ≤ q)
    (right : q < b.1) :
    read q (pre ++ a :: b :: ps) = line q a b := by
  rw [at_suffix order left, scan, ite_eq_left right]
  split <;> grind

theorem last_equal (order : Ordered (pre ++ a :: ps)) (last : ∀ b ∈ ps, a.1 < b.1) :
    read a.1 (pre ++ a :: ps) = a.2 := by
  cases ps with
  | nil => exact right_extension order Rat.le_refl
  | cons b ps =>
    have gap := last b List.mem_cons_self
    rw [neighbors order Rat.le_refl gap, (ends gap).1]

-- A shortcut returning the entire input score vector at matching
-- locations is sound exactly when each run agrees with its last score.
def Consistent (ps : List Point) :=
  ∀ a ∈ ps, ∀ b ∈ ps, a.1 = b.1 → a.2 = b.2

theorem replay_iff (order : Ordered ps) :
    (∀ a ∈ ps, read a.1 ps = a.2) ↔ Consistent ps := by
  constructor
  · intro replay a ha b hb eq
    rw [← replay a ha, ← replay b hb, eq]
  · intro same a ha
    obtain ⟨pre, tail, rfl⟩ := List.append_of_mem ha
    rw [at_suffix order Rat.le_refl]
    have more := (List.pairwise_cons.mp (List.pairwise_append.mp order).2.1).1
    have fixed (b : Point) (hb : b ∈ tail) (eq : a.1 = b.1) : a.2 = b.2 :=
      same a ha b (by simp [hb]) eq
    clear same ha order
    induction tail with
    | nil => rfl
    | cons b tail ih =>
      have le := more b List.mem_cons_self
      by_cases eq : a.1 = b.1
      · have y := fixed b List.mem_cons_self eq
        have : a = b := Prod.ext eq y
        subst b
        rw [skip Rat.le_refl Rat.le_refl]
        exact ih (fun _ h => more _ (List.mem_cons_of_mem a h))
          (fun _ h => fixed _ (List.mem_cons_of_mem a h))
      · have gap := Rat.lt_of_le_of_ne le eq
        rw [scan, ite_eq_left gap, (ends gap).1]
        split <;> rfl

theorem strict_replay (order : Strict ps) (ha : a ∈ ps) : read a.1 ps = a.2 := by
  obtain ⟨pre, tail, rfl⟩ := List.append_of_mem ha
  exact last_equal (order.imp Rat.le_of_lt)
    (List.pairwise_cons.mp (List.pairwise_append.mp order).2.1).1

end KnotCurve
