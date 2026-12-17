import RowUnits

namespace SketchBuckets

-- One term per signed coordinate, including the optional bias. Distinct
-- coordinates may land in the same bin. Nothing here requires that the
-- hash function be injective, independent or uniformly distributed.
abbrev Term := Nat × Rat
abbrev Terms := List Term
def Valid (m : Nat) (xs : Terms) := ∀ e ∈ xs, e.1 < m
def eval (xs : Terms) (f : Nat → Rat) := (xs.map fun e => e.2 * f e.1).sum
def atBin (xs : Terms) (k : Nat) := eval xs fun j => if j = k then 1 else 0

variable {m k : Nat} {xs ys : Terms}

theorem cons_bin (e : Term) (xs : Terms) (k : Nat) :
    atBin (e :: xs) k = (if e.1 = k then e.2 else 0) + atBin xs k := by
  unfold atBin eval
  split <;> simp_all

def add (s : Nat → Rat) (e : Term) (k : Nat) :=
  if e.1 = k then s k + e.2 else s k

theorem collision_sum (xs : Terms) (s : Nat → Rat) (k : Nat) :
    xs.foldl add s k = s k + atBin xs k := by
  induction xs generalizing s with
  | nil => simp [atBin, eval, Rat.add_zero]
  | cons e xs ih =>
    rw [List.foldl_cons, ih, cons_bin, add]
    split <;> grind

def values (xs : Terms) (k : Nat) :=
  (xs.filter fun e => e.1 == k).map Prod.snd

theorem bin_values (xs : Terms) (k : Nat) : (values xs k).sum = atBin xs k := by
  induction xs with
  | nil => rfl
  | cons e xs ih =>
    rw [cons_bin, ← ih]
    by_cases same : e.1 = k <;> simp [values, same, Rat.zero_add]

-- Use one unscaled sum per bucket. The high lane may be rounded;
-- as in RowUnits, this identity assumes exact residual arithmetic.
def factor (xs : Terms) (scale : Rat) (bias : Option Term) :=
  (xs.map (fun e => (e.1, e.2 * scale))) ++ bias.toList

theorem corrected_factor (xs : Terms) (k : Nat) (scale : Rat) (bias : Option Term)
    (rounded : Rat → Rat → Rat) :
    let lanes := (values xs k).foldl (RowUnits.accumulate rounded) (0,0)
    lanes.1 * scale + atBin bias.toList k + lanes.2 * scale =
      atBin (factor xs scale bias) k := by
  have linear : atBin (factor xs scale bias) k =
      atBin xs k * scale + atBin bias.toList k := by
    induction xs with
    | nil => simp [factor, atBin, eval, Rat.zero_add]
    | cons e xs ih =>
      rw [show factor (e :: xs) scale bias = (e.1, e.2*scale) :: factor xs scale bias from rfl,
        cons_bin, ih, cons_bin]
      dsimp only
      split <;> grind
  have exactSum := RowUnits.corrected_mass rounded (values xs k) (0,0)
  rw [bin_values] at exactSum
  dsimp only at exactSum ⊢
  rw [linear]
  grind

theorem omitted_zero (xs : Terms) (k : Nat) :
    atBin (xs.filter fun e => e.2 != 0) k = atBin xs k := by
  induction xs with
  | nil => rfl
  | cons e xs ih =>
    rw [cons_bin]
    by_cases zero : e.2 = 0
    · simp [zero, ih, Rat.zero_add]
    · simp [zero, cons_bin, ih]

-- Replacing a possibly long term list by one value per bucket must
-- preserve *every* linear test, not just the total over the buckets.
def collect (m : Nat) (xs : Terms) :=
  (List.range m).map fun j => (j, atBin xs j)

theorem collected_at (xs : Terms) (valid : k < m) :
    (collect m xs).length = m ∧ (collect m xs)[k]? = some (k, atBin xs k) := by
  simp [collect, List.getElem?_range valid]

theorem collected_range (m : Nat) (xs : Terms) : Valid m (collect m xs) := by
  intro e he
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp he
  exact List.mem_range.mp hj

private theorem select (e : Term) (f : Nat → Rat) (m : Nat) :
    ((List.range m).map fun k => (if e.1 = k then e.2 else 0) * f k).sum =
      if e.1 < m then e.2 * f e.1 else 0 := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
    split <;> split <;> split <;> grind

private theorem distribute (f g : Nat → Rat) (ks : List Nat) :
    (ks.map fun k => f k + g k).sum = (ks.map f).sum + (ks.map g).sum := by
  induction ks with
  | nil => simp [Rat.add_zero]
  | cons k ks ih => simp only [List.map_cons, List.sum_cons, ih]; grind

theorem collected_eval (valid : Valid m xs) (f : Nat → Rat) :
    eval (collect m xs) f = eval xs f := by
  induction xs with
  | nil =>
    simp only [collect, eval, atBin, List.map_map, Function.comp_def, List.map_nil,
      List.sum_nil, Rat.zero_mul]
    induction m with
    | zero => rfl
    | succ m ih => simp [List.range_succ, ih (by simp [Valid]), Rat.add_zero]
  | cons e xs ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp valid
    have rest := ih tail
    simp only [collect, eval, List.map_map, Function.comp_def] at rest ⊢
    simp only [cons_bin, Rat.add_mul, List.map_cons, List.sum_cons]
    rw [distribute, select, ite_eq_left head, rest]

theorem collected_bin (valid : Valid m xs) (k : Nat) :
    atBin (collect m xs) k = atBin xs k := collected_eval valid _

-- The full tensor expansion: choose an entry from each factor, multiply
-- their signed values and add their addresses modulo the output width.
def pair (m : Nat) (a b : Term) : Term := ((a.1 + b.1) % m, a.2 * b.2)
def cross (m : Nat) (xs ys : Terms) := xs.flatMap (fun a => ys.map (pair m a))

theorem wrap (pos : 0 < m) (a b c : Term) :
    (pair m a b).1 < m ∧ (pair m (pair m a b) c).1 = (a.1+b.1+c.1) % m := by
  exact ⟨Nat.mod_lt _ pos, Nat.mod_add_mod _ _ _⟩

theorem cross_valid (pos : 0 < m) (xs ys : Terms) : Valid m (cross m xs ys) := by
  intro e he
  obtain ⟨a, _, hit⟩ := List.mem_flatMap.mp he
  obtain ⟨b, _, rfl⟩ := List.mem_map.mp hit
  exact Nat.mod_lt _ pos

private theorem scaled (a : Term) (ys : Terms) (f : Nat → Rat) :
    eval (ys.map (pair m a)) f = a.2 * eval ys (fun j => f ((a.1+j) % m)) := by
  induction ys with
  | nil => simp [eval]
  | cons b ys ih =>
    unfold eval at *
    simp only [List.map_cons, List.sum_cons, ih, pair]
    grind

theorem cross_eval (m : Nat) (xs ys : Terms) (f : Nat → Rat) :
    eval (cross m xs ys) f = eval xs (fun i => eval ys (fun j => f ((i+j) % m))) := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    rw [show cross m (a :: xs) ys = ys.map (pair m a) ++ cross m xs ys from rfl]
    have app (u v : Terms) : eval (u ++ v) f = eval u f + eval v f := by
      simp only [eval, List.map_append, List.sum_append]
    rw [app, scaled, ih]
    rfl

theorem circular_convolution (left : Valid m xs) (right : Valid m ys) (k : Nat) :
    atBin (cross m (collect m xs) (collect m ys)) k = atBin (cross m xs ys) k := by
  rw [atBin, cross_eval, collected_eval left, atBin, cross_eval]
  exact congrArg (eval xs) (funext fun _ => collected_eval right _)

def tensor (m : Nat) : List Terms → Terms
  | [] => [(0,1)]
  | xs :: rest => cross m xs (tensor m rest)

-- Exact target of the FFT path; floating-point spectral multiplication
-- and normalization are compared separately to direct expansion.
def sketch (m : Nat) : List Terms → Terms
  | [] => collect m [(0,1)]
  | xs :: rest => collect m (cross m (collect m xs) (sketch m rest))

theorem tensor_range (pos : 0 < m) (factors : List Terms) : Valid m (tensor m factors) := by
  cases factors with
  | nil => simpa [Valid, tensor] using pos
  | cons xs rest => exact cross_valid pos _ _

theorem tensor_sketch (pos : 0 < m) (factors : List Terms)
    (valid : ∀ xs ∈ factors, Valid m xs) :
    sketch m factors = collect m (tensor m factors) := by
  induction factors with
  | nil => rfl
  | cons xs rest ih =>
    obtain ⟨first, others⟩ := List.forall_mem_cons.mp valid
    rw [sketch, ih others, tensor]
    apply List.map_congr_left
    intro j _
    rw [circular_convolution first (tensor_range pos rest)]

theorem direct_bucket (factors : List Terms) (valid : ∀ xs ∈ factors, Valid m xs)
    (inside : k < m) :
    (sketch m factors)[k]? = some (k, atBin (tensor m factors) k) := by
  rw [tensor_sketch (by omega) factors valid]
  exact (collected_at _ inside).2

theorem degree_one (valid : Valid m xs) (inside : k < m) :
    (sketch m [xs])[k]? = some (k, atBin xs k) := by
  rw [direct_bucket [xs] (by simpa using valid) inside]
  have eq : tensor m [xs] = xs := by
    simp only [tensor, cross, List.map_cons, List.map_nil]
    induction xs with
    | nil => rfl
    | cons e xs ih =>
      obtain ⟨head, tail⟩ := List.forall_mem_cons.mp valid
      rw [List.flatMap_cons, ih tail]
      simp [pair, Nat.mod_eq_of_lt head]
  rw [eq]

end SketchBuckets
