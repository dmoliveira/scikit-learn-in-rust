import KnotCurve

namespace SegmentRound

open KnotCurve

-- Each term stores a value and a signed weight. Two weights at the
-- same value can encode a distance too large to store as one number.
abbrev Terms := List (Rat × Rat)
def mass (ts : Terms) := (ts.map Prod.snd).sum
def dot (ts : Terms) := (ts.map fun p => p.1*p.2).sum
def mean (ts : Terms) := dot ts / mass ts
def terms (q : Rat) (a b : Point) : Terms :=
  [(a.2,b.1), (a.2,-q), (b.2,q), (b.2,-a.1)]

variable {a b : Point} {q t y z u v d : Rat} {ts : Terms}

theorem grouped (q : Rat) (a b : Point) :
    mass (terms q a b) = b.1-a.1 ∧
    dot (terms q a b) = a.2*(b.1-q)+b.2*(q-a.1) := by
  simp only [terms, dot, mass, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  grind

theorem interior (order : a.1 < b.1) (left : a.1 < q) (right : q < b.1) :
    0 < b.1-q ∧ 0 < q-a.1 ∧ 0 < mass (terms q a b) ∧ mean (terms q a b) = line q a b := by
  obtain ⟨m,n⟩ := grouped q a b
  rw [mean, n, m, (formulas q order).2.2]
  grind

theorem blocks (a b : Rat) (l : 0 < u) (r : 0 < v) :
    0 < mass [(a,u),(b,v)] ∧ mean [(a,u),(b,v)] = a + (b-a)*(v/(u+v)) := by
  have := Rat.mul_inv_cancel (u+v) (by grind)
  simp only [mean, dot, mass, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    Rat.add_zero, Rat.div_def]
  grind

-- The fallback compares a candidate y with one finite neighbor z.
-- The exact cross products decide even when forming y+z would overflow.
def gap (ts : Terms) (y z : Rat) :=
  (ts.map fun p => 2*p.1*p.2 - y*p.2 - z*p.2).sum
def prefer (ts : Terms) (y z : Rat) (odd : Bool) :=
  (gap ts y z < 0 ∧ z < y) ∨ (0 < gap ts y z ∧ y < z) ∨ (gap ts y z = 0 ∧ odd)

theorem cross (ts : Terms) (y z : Rat) :
    gap ts y z = 2 * dot ts - (y+z) * mass ts := by
  induction ts with
  | nil => simp [gap, dot, mass, Rat.sub_self]
  | cons p ts ih =>
    simp only [dot, mass, gap, List.map_cons, List.sum_cons] at ih ⊢
    grind

theorem midpoint (pos : 0 < mass ts) (y z : Rat) :
    (gap ts y z < 0 ↔ 2*mean ts < y+z) ∧
    (0 < gap ts y z ↔ y+z < 2*mean ts) ∧
    (gap ts y z = 0 ↔ y+z = 2*mean ts) := by
  have eq : mean ts * mass ts = dot ts := Rat.div_mul_cancel (Rat.ne_of_gt pos)
  have := Rat.mul_lt_mul_right (a := y+z) (b := 2*mean ts) pos
  have := Rat.mul_lt_mul_right (a := 2*mean ts) (b := y+z) pos
  rw [cross]
  grind

def error (t y : Rat) := (t-y)*(t-y)

theorem distances (lt : y < z) (t : Rat) :
    (error t y < error t z ↔ 2*t < y+z) ∧
    (error t z < error t y ↔ y+z < 2*t) ∧
    (error t y = error t z ↔ 2*t = y+z) := by
  have pos : 0 < z-y := by grind
  have := Rat.mul_lt_mul_right (a := y+z) (b := 2*t) pos
  have := Rat.mul_lt_mul_right (a := 2*t) (b := y+z) pos
  unfold error
  grind

-- Each accepted step strictly decreases distance, or stays at the same
-- distance and leaves an odd significand for its adjacent even neighbor.
theorem improvement (pos : 0 < mass ts) (diff : y ≠ z) (odd : Bool) :
    prefer ts y z odd ↔
      error (mean ts) z < error (mean ts) y ∨
      (error (mean ts) z = error (mean ts) y ∧ odd) := by
  have := midpoint pos y z
  unfold prefer
  by_cases lt : y < z
  · have := distances lt (mean ts)
    grind
  · have := distances (show z < y by grind) (mean ts)
    grind

-- For each competitor on either side, testing the immediate neighbor
-- suffices. No uniform spacing is assumed across an exponent boundary.
theorem stopped (pos : 0 < mass ts) (odd : Bool)
    (between : (y < u ∧ u ≤ z) ∨ (z ≤ u ∧ u < y)) (stay : ¬ prefer ts y u odd) :
    error (mean ts) y ≤ error (mean ts) z ∧
      (error (mean ts) y = error (mean ts) z → u = z ∧ odd = false) := by
  have := midpoint pos y u
  unfold prefer at stay
  rcases between with h | h
  · have := distances (show y < z by grind) (mean ts)
    grind
  · have := distances (show z < y by grind) (mean ts)
    grind

theorem monotone (lt : u < v) (left : error u y ≤ error u z) (right : error v z ≤ error v y) :
    y ≤ z := by
  by_cases bad : z < y
  · have := distances bad u
    have := distances bad v
    grind
  exact Rat.not_lt.mp bad

-- Assign the *computed* distances, products, sum and quotient arbitrary
-- values. Adding back their exact errors gives the full original residual.
theorem residual (order : a.1 < b.1) (q u v d p r s y : Rat) :
    ((a.2*u-p) + (b.2*v-r)) + ((p+r-s) + (s-y*d)) +
      (a.2*(b.1-q-u) + b.2*(q-a.1-v)) - y*(b.1-a.1-d) =
        (line q a b - y)*(b.1-a.1) := by
  have eq := Rat.div_mul_cancel (a := a.2*(b.1-q)+b.2*(q-a.1))
    (show b.1-a.1 ≠ 0 by grind)
  rw [(formulas q order).2.2]
  grind

-- The filter is conditional on a bound for the remaining scaled error.
-- The bound must include both residual evaluation and the final division.
theorem certified {radius budget tail m : Rat} (pos : 0 < d)
    (low : -m ≤ tail ∧ tail ≤ m)
    (bound : -budget ≤ (t-(y+tail))*d ∧ (t-(y+tail))*d ≤ budget)
    (room : budget < (radius-m)*d)
    (spacing : z ≤ y-2*radius ∨ y+2*radius ≤ z) :
    error t y < error t z := by
  have upper := Rat.mul_lt_mul_right (a := t-y-tail) (b := radius-m) pos
  have lower := Rat.mul_lt_mul_right (a := m-radius) (b := t-y-tail) pos
  have near : y-radius < t ∧ t < y+radius := by grind
  rcases spacing with h | h
  · exact (distances (show z < y by grind) t).2.1.mpr (by grind)
  · exact (distances (show y < z by grind) t).1.mpr (by grind)

end SegmentRound
