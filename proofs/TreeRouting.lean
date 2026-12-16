import Std

namespace TreeRouting

-- Integer ranks preserve the order of the rounded feature values and
-- stored thresholds, including equality. A missing reading (NaN in a
-- query, the search sentinel in a sorted column) is distinct from the
-- +∞ cut that sends *all finite* readings left.
abbrev Row := Nat → Option Int

structure Cut where
  feature : Nat
  threshold : Option Int
  missingLeft : Bool

def goesLeft (threshold : Option Int) (missingLeft : Bool) : Option Int → Bool
  | none => missingLeft
  | some v => match threshold with
    | none => true
    | some t => decide (v ≤ t)

def Cut.left (c : Cut) (x : Row) := goesLeft c.threshold c.missingLeft (x c.feature)

-- If no missing training value was seen, use the larger child by
-- active row count. Equal counts go right, regardless of weight.
def store (c : Cut) (missing n total : Nat) : Cut :=
  { c with missingLeft := if missing = 0 then decide (n > total - n) else c.missingLeft }

theorem missing_route (c : Cut) (n r : Nat) (x : Row) (absent : x c.feature = none) :
    ((store c 0 n (n+r)).left x = true ↔ r < n) ∧
    (store c 0 n (n+n)).left x = false ∧
    ∀ m, 0 < m → (store c m n (n+r)).left x = c.missingLeft := by
  simp [store, Cut.left, absent, goesLeft]
  intro m hm
  simp [Nat.ne_of_gt hm]

-- Extra trees tally one proposed cut directly. Overwriting the default
-- direction after that tally cannot change any active training decision.
theorem stored_decisions (c : Cut) (x : Nat → Row) (rows : List Nat) (n : Nat) :
    let missing := rows.countP (fun i => (x i c.feature).isNone)
    let saved := store c missing n rows.length
    rows.filter (fun i => saved.left (x i)) = rows.filter (fun i => c.left (x i)) := by
  intro missing saved
  apply List.filter_congr
  intro i hi
  by_cases zero : missing = 0
  · have someValue := List.countP_eq_zero.mp zero i hi
    cases h : x i c.feature <;> simp [saved, store, Cut.left, goesLeft, h] at someValue ⊢
  · simp [saved, store, zero]

-- The sorted scan moves the missing block (if requested) and then a
-- finite prefix. A separating cut has all prefix values ≤ t and all
-- remaining values > t. Compare multisets: unstable sorting of tied
-- keys cannot change which row IDs contribute to either child.
def Side (c : Cut) (x : Nat → Row) (rows : List Nat) (b : Bool) :=
  ∀ i ∈ rows, c.left (x i) = b

theorem sorted_scan (c : Cut) (x : Nat → Row) (rows lo hi missing : List Nat)
    (order : rows.Perm (lo ++ hi ++ missing))
    (lower : Side c x lo true) (upper : Side c x hi false)
    (absent : ∀ i ∈ missing, x i c.feature = none)
    (finite : ∀ i ∈ lo ++ hi, (x i c.feature).isSome) :
    let moved := if c.missingLeft then missing ++ lo else lo
    let kept := if c.missingLeft then hi else hi ++ missing
    let saved := store c missing.length moved.length rows.length
    (rows.filter (fun i => saved.left (x i))).Perm moved ∧
      (rows.filter (fun i => !saved.left (x i))).Perm kept := by
  intro moved kept saved
  have unchanged (i : Nat) (h : i ∈ lo ++ hi) : saved.left (x i) = c.left (x i) := by
    have valid := finite i h
    cases eq : x i c.feature <;> simp [saved, store, Cut.left, goesLeft, eq] at valid ⊢
  have left (i : Nat) (h : i ∈ lo) : saved.left (x i) = true :=
    (unchanged i (List.mem_append_left _ h)).trans (lower i h)
  have right (i : Nat) (h : i ∈ hi) : saved.left (x i) = false :=
    (unchanged i (List.mem_append_right _ h)).trans (upper i h)
  have miss (i : Nat) (h : i ∈ missing) : saved.left (x i) = c.missingLeft := by
    have ne := List.ne_nil_of_mem h
    simp [saved, store, Cut.left, goesLeft, absent i h, ne]
  refine ⟨(order.filter _).trans ?_, (order.filter _).trans ?_⟩
  all_goals
    rw [List.filter_append, List.filter_append]
    cases dir : c.missingLeft <;> rw [dir] at miss
  · rw [List.filter_eq_self.mpr left, List.filter_eq_nil_iff.mpr (by simpa using right),
        List.filter_eq_nil_iff.mpr (by simpa using miss)]
    simp [moved, dir]
  · rw [List.filter_eq_self.mpr left, List.filter_eq_nil_iff.mpr (by simpa using right),
        List.filter_eq_self.mpr miss]
    simpa [moved, dir] using (List.perm_append_comm (l₁ := lo) (l₂ := missing))
  · rw [List.filter_eq_nil_iff.mpr (by simpa using left), List.filter_eq_self.mpr (by simpa using right),
        List.filter_eq_self.mpr (by simpa using miss)]
    simp [kept, dir]
  · rw [List.filter_eq_nil_iff.mpr (by simpa using left), List.filter_eq_self.mpr (by simpa using right),
        List.filter_eq_nil_iff.mpr (by simpa using miss)]
    simp [kept, dir]

-- A finite candidate uses adjacent *distinct* endpoints. Only the
-- interval condition is needed, including the case t = a. The midpoint
-- arithmetic and the f32 conversion are tested in Rust.
theorem finite_boundary (feature : Nat) (dir : Bool) (x : Nat → Row)
    (lo hi : List Nat) (a b t : Int) (sep : a ≤ t ∧ t < b)
    (low : ∀ i ∈ lo, ∃ v, x i feature = some v ∧ v ≤ a)
    (suffix : ∀ i ∈ hi, ∃ v, x i feature = some v ∧ b ≤ v) :
    let c := Cut.mk feature (some t) dir
    Side c x lo true ∧ Side c x hi false ∧ goesLeft (some t) dir (some t) = true := by
  intro c
  refine ⟨?_, ?_, by simp [goesLeft]⟩
  · intro i hi
    obtain ⟨v, eq, le⟩ := low i hi
    simp [c, Cut.left, goesLeft, eq, Int.le_trans le sep.1]
  · intro i hi
    obtain ⟨v, eq, le⟩ := suffix i hi
    simp [c, Cut.left, goesLeft, eq]
    omega

theorem missing_boundary (feature : Nat) (x : Nat → Row) (lo : List Nat)
    (finite : ∀ i ∈ lo, (x i feature).isSome) :
    let c := Cut.mk feature none false
    Side c x lo true ∧ Side c x [] false ∧ goesLeft none false none = false := by
  intro c
  refine ⟨?_, by simp [Side], rfl⟩
  intro i hi
  have := finite i hi
  cases eq : x i feature <;> simp [eq, c, Cut.left, goesLeft] at this ⊢

-- The in-place loop in split::grow. Read the current position and
-- the cut position from the *current* buffer, not the original list.
-- A failed read propagates none; the proof rules both failures out.
def scan (p : Nat → Bool) : Nat → Nat → Nat → List Nat → Option (List Nat × List Nat)
  | 0, _, cut, rows => some (rows.splitAt cut)
  | fuel+1, j, cut, rows => do
    let i ← rows[j]?
    if p i then
      let displaced ← rows[cut]?
      scan p fuel (j+1) (cut+1) ((rows.set cut i).set j displaced)
    else
      scan p fuel (j+1) cut rows

private theorem swap_front (a b rest : List Nat) (i : Nat) :
    let rows := a ++ b ++ i :: rest
    ∃ b' v, b'.Perm b ∧ rows[a.length]? = some v ∧
      (rows.set a.length i).set (a ++ b).length v = (a ++ [i]) ++ b' ++ rest := by
  intro rows
  cases b with
  | nil =>
    refine ⟨[], i, .rfl, ?_, ?_⟩
    · simp [rows]
    · simp [rows, List.set_append_right]
  | cons v vs =>
    refine ⟨vs ++ [v], v, List.perm_append_comm, ?_, ?_⟩
    · simp [rows]
    · rw [show rows = a ++ v :: (vs ++ i :: rest) by simp [rows],
        List.set_append_right _ _ (Nat.le_refl _), Nat.sub_self, List.set_cons_zero,
        List.length_append, List.set_append_right _ _ (by omega),
        Nat.add_sub_cancel_left, List.length_cons, List.set_cons_succ,
        List.set_append_right _ _ (Nat.le_refl _), Nat.sub_self, List.set_cons_zero]
      simp

-- At cursor j the buffer consists of a stable left block, a right
-- block in unspecified order, and a completely untouched suffix.
private theorem scan_tail (p : Nat → Bool) (a b rest : List Nat) :
    ∃ right, scan p rest.length (a ++ b).length a.length (a ++ b ++ rest) =
      some (a ++ rest.filter p, right) ∧ right.Perm (b ++ rest.filter (fun i => !p i)) := by
  induction rest generalizing a b with
  | nil => exact ⟨b, by simp [scan, List.splitAt_eq], by simp⟩
  | cons i rest ih =>
    have here : (a ++ b ++ i :: rest)[(a ++ b).length]? = some i := by
      rw [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]; rfl
    rw [List.length_cons, scan, here]
    cases h : p i with
    | false =>
      obtain ⟨right, run, perm⟩ := ih a (b ++ [i])
      refine ⟨right, ?_, by simpa [h] using perm⟩
      simpa [h, Nat.add_assoc] using run
    | true =>
      obtain ⟨b', v, perm, atCut, swapped⟩ := swap_front a b rest i
      obtain ⟨right, run, order⟩ := ih (a ++ [i]) b'
      refine ⟨right, ?_, by simpa [h] using order.trans (perm.append_right _)⟩
      have len : (a ++ [i] ++ b').length = (a ++ b).length + 1 := by
        simp [perm.length_eq]; omega
      rw [len, show (a ++ [i]).length = a.length + 1 by simp] at run
      simp only [Option.bind_eq_bind, Option.bind_some, h, atCut, swapped, List.filter_cons_of_pos h,
        ite_true]
      simpa using run

theorem in_place_partition (p : Nat → Bool) (rows : List Nat) :
    ∃ right, scan p rows.length 0 0 rows = some (rows.filter p, right) ∧
      right.Perm (rows.filter (fun i => !p i)) := by
  simpa using scan_tail p [] [] rows

-- Both candidate scans feed this guard. Exact cardinality matters:
-- initializing the next node reads rows[0], and both children must
-- shrink even when there is no user-specified depth limit.
theorem child_bounds (p : Nat → Bool) (rows : List Nat) (n minimum : Nat)
    (count : (rows.filter p).length = n)
    (positive : 0 < minimum) (accept : minimum ≤ min n (rows.length - n)) :
    ∃ l r, scan p rows.length 0 0 rows = some (l, r) ∧
      l.length = n ∧ r.length = rows.length - n ∧
      minimum ≤ l.length ∧ l.length < rows.length ∧
      minimum ≤ r.length ∧ r.length < rows.length := by
  obtain ⟨right, run, perm⟩ := in_place_partition p rows
  have total (xs : List Nat) :
      (xs.filter p).length + (xs.filter fun i => !p i).length = xs.length := by
    induction xs with
    | nil => simp
    | cons i rest ih => cases h : p i <;> simp [h] <;> omega
  have := total rows
  have := perm.length_eq
  exact ⟨_, right, run, count, by omega, by omega, by omega, by omega, by omega⟩

-- A finished tree remembers the chosen cuts and opaque leaf payloads.
-- No split optimality, statistics or sampling assumptions are needed
-- for the layout and traversal results.
inductive Tree (α : Type) where
  | leaf (v : α)
  | branch (cut : Cut) (l r : Tree α)

inductive Node (α : Type) where
  | leaf (v : α)
  | split (cut : Cut) (right : Nat)

variable {α : Type}

def Tree.nodes : Tree α → Nat
  | .leaf _ => 1
  | .branch _ l r => 1 + l.nodes + r.nodes

def Tree.leaves : Tree α → Nat
  | .leaf _ => 1
  | .branch _ l r => l.leaves + r.leaves

def Tree.depth : Tree α → Nat
  | .leaf _ => 0
  | .branch _ l r => max l.depth r.depth + 1

-- The reference layout needs the size of the entire left subtree.
def emit (base : Nat) : Tree α → List (Node α)
  | .leaf v => [.leaf v]
  | .branch c l r =>
    let right := base + 1 + l.nodes
    .split c right :: (emit (base+1) l ++ emit right r)

private theorem emit_length (t : Tree α) (base : Nat) : (emit base t).length = t.nodes := by
  induction t generalizing base with
  | leaf => rfl
  | branch _ _ _ il ir => simp [emit, Tree.nodes, il, ir]; omega

theorem leaf_count (t : Tree α) :
    t.nodes + 1 = 2 * t.leaves ∧ ((emit 0 t).length + 1) / 2 = t.leaves := by
  rw [emit_length]
  induction t with
  | leaf => simp [Tree.nodes, Tree.leaves]
  | branch _ _ _ il ir => simp only [Tree.nodes, Tree.leaves]; omega

-- Require the minimum only at accepted cuts. An unsplit root can
-- legitimately have fewer than `minimum` active rows. The recursive
-- checks use the actual slices returned by the in-place partition.
def accepted (x : Nat → Row) (minimum : Nat) (rows : List Nat) : Tree α → Prop
  | .leaf _ => True
  | .branch c l r =>
    let p := fun i => c.left (x i)
    let n := (rows.filter p).length
    minimum ≤ min n (rows.length - n) ∧
      ∀ a b, scan p rows.length 0 0 rows = some (a, b) →
        accepted x minimum a l ∧ accepted x minimum b r

theorem size_bound (t : Tree α) (x : Nat → Row) (minimum : Nat) (rows : List Nat)
    (positive : 0 < minimum) (cuts : accepted x minimum rows t) :
    t.depth + 1 ≤ t.leaves ∧ t.leaves * minimum ≤ max minimum rows.length := by
  induction t generalizing rows with
  | leaf => simp [Tree.depth, Tree.leaves, Nat.le_max_left]
  | branch c l r il ir =>
    obtain ⟨guard, sub⟩ := cuts
    obtain ⟨a, b, run, na, nb, ha, _, hb, _⟩ :=
      child_bounds (fun i => c.left (x i)) rows _ minimum rfl positive guard
    obtain ⟨left, right⟩ := sub a b run
    obtain ⟨dl, ml⟩ := il a left
    obtain ⟨dr, mr⟩ := ir b right
    rw [Tree.depth, Tree.leaves, Nat.add_mul]
    omega

-- The depth-first stack pushes the right job first and the left job
-- last. Fail if a pending right job does not point to a stored split.
def patch (buf : List (Node α)) : Option Nat → Option (List (Node α))
  | none => some buf
  | some parent =>
    match buf[parent]? with
    | some (.split c _) => some (buf.set parent (.split c buf.length))
    | _ => none

abbrev Job (α : Type) := Tree α × Nat × Option Nat

def grow : Nat → List (Job α) → List (Node α) → Nat → Option (List (Node α) × Nat)
  | 0, todo, buf, depth => if todo.isEmpty then some (buf, depth) else none
  | _+1, [], buf, depth => some (buf, depth)
  | fuel+1, (t, d, parent) :: todo, buf, depth => do
    let id := buf.length
    let ready ← patch buf parent
    match t with
    | .leaf v => grow fuel todo (ready ++ [.leaf v]) (max depth d)
    | .branch c l r =>
      grow fuel ((l, d+1, none) :: (r, d+1, some id) :: todo)
        (ready ++ [.split c 0]) (max depth d)

private theorem patch_length {buf ready : List (Node α)} {parent : Option Nat}
    (ok : patch buf parent = some ready) : ready.length = buf.length := by
  cases parent with
  | none => simp_all [patch]
  | some =>
    simp only [patch] at ok
    split at ok
    · rw [← Option.some.inj ok, List.length_set]
    · contradiction

private theorem patch_right (buf left : List (Node α)) (c : Cut) :
    patch (buf ++ [.split c 0] ++ left) (some buf.length) =
      some (buf ++ [.split c (buf.length + 1 + left.length)] ++ left) := by
  simp [patch, List.set_append_right, Nat.add_assoc, Nat.add_comm 1]

-- The pending stack and earlier nodes may be arbitrary. Processing
-- this job consumes its subtree's node count worth of steps and
-- contributes its deepest absolute level to the running maximum.
private theorem finish_job (t : Tree α) (d : Nat) (parent : Option Nat) (todo : List (Job α))
    (buf ready : List (Node α)) (depth extra : Nat) (ok : patch buf parent = some ready) :
    grow (t.nodes + extra) ((t, d, parent) :: todo) buf depth =
      grow extra todo (ready ++ emit buf.length t) (max depth (d + t.depth)) := by
  induction t generalizing d parent todo buf ready depth extra with
  | leaf =>
    rw [Tree.nodes, Nat.add_comm, grow, ok]
    rfl
  | branch c l r il ir =>
    have len := patch_length ok
    rw [Tree.nodes, show 1 + l.nodes + r.nodes + extra = l.nodes + (r.nodes + extra) + 1 by omega,
      grow, ok, ← len]
    simp only [Option.bind_eq_bind, Option.bind_some]
    rw [il _ none _ _ _ _ _ rfl, ir _ _ _ _ _ _ _ (patch_right _ _ c),
      List.length_append, List.length_append, List.length_singleton, emit_length, emit]
    have depth_eq :
        max (max (max depth d) (d+1+l.depth)) (d+1+r.depth) =
          max depth (d + (Tree.branch c l r).depth) := by
      rw [Tree.depth]; omega
    rw [depth_eq]
    simp

theorem stack_layout (t : Tree α) :
    grow t.nodes [(t, 0, none)] [] 0 = some (emit 0 t, t.depth) := by
  simpa [grow] using finish_job t 0 none [] [] [] 0 0 rfl

-- A recursive specification returning the absolute ID as well as the
-- payload. Repeated leaf values cannot hide an incorrect destination.
def locate (x : Row) (base : Nat) : Tree α → Nat × α
  | .leaf v => (base, v)
  | .branch c l r =>
    if c.left x then locate x (base+1) l else locate x (base+1+l.nodes) r

-- Tree::leaf reads one flat node per iteration. Missing indices and
-- exhausted fuel both fail; even the leaf read consumes one step.
def walk (buf : List (Node α)) (x : Row) : Nat → Nat → Option (Nat × α)
  | 0, _ => none
  | fuel+1, id =>
    match buf[id]? with
    | none => none
    | some (.leaf v) => some (id, v)
    | some (.split c right) => walk buf x fuel (if c.left x then id+1 else right)

private theorem walk_subtree (t : Tree α) (x : Row) (buf before after : List (Node α))
    (base fuel : Nat) (start : before.length = base)
    (layout : buf = before ++ (emit base t ++ after)) (limit : t.depth < fuel) :
    walk buf x fuel base = some (locate x base t) := by
  induction t generalizing before after base fuel with
  | leaf v =>
    cases fuel with
    | zero => omega
    | succ fuel =>
      rw [walk, layout, List.getElem?_append_right (Nat.le_of_eq start), start, Nat.sub_self]
      rfl
  | branch c l r il ir =>
    cases fuel with
    | zero => omega
    | succ fuel =>
      let node := Node.split (α := α) c (base+1+l.nodes)
      have root : buf[base]? = some node := by
        rw [layout, List.getElem?_append_right (Nat.le_of_eq start), start, Nat.sub_self]
        rfl
      rw [Tree.depth] at limit
      rw [walk, root, locate]
      simp only [node]
      cases h : c.left x with
      | true =>
        exact il (before ++ [node]) (emit (base+1+l.nodes) r ++ after) (base+1) fuel
          (by simp [start]) (by simp [layout, emit, node]) (by omega)
      | false =>
        exact ir (before ++ [node] ++ emit (base+1) l) after (base+1+l.nodes) fuel
          (by simp [start, emit_length]; omega) (by simp [layout, emit, node]) (by omega)

private theorem reads_leaf (buf : List (Node α)) (x : Row) (fuel base id : Nat) (v : α)
    (done : walk buf x fuel base = some (id, v)) : buf[id]? = some (.leaf v) := by
  induction fuel generalizing base with
  | zero => simp [walk] at done
  | succ fuel ih =>
    rw [walk] at done
    split at done
    · contradiction
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj done)
      assumption
    · exact ih _ done

-- For every query, including queries unseen at fit, traversal of the
-- stack-built buffer returns the reference ID and payload in at most
-- depth + 1 reads. The returned address is an actual stored leaf.
theorem flat_traversal (t : Tree α) (x : Row) :
    let buf := emit 0 t
    let answer := locate x 0 t
    grow t.nodes [(t, 0, none)] [] 0 = some (buf, t.depth) ∧
      walk buf x (t.depth+1) 0 = some answer ∧
      answer.1 < buf.length ∧ buf[answer.1]? = some (.leaf answer.2) := by
  intro buf answer
  have done : walk buf x (t.depth+1) 0 = some answer :=
    walk_subtree t x buf [] [] 0 _ rfl (by simp [buf]) (by omega)
  have read := reads_leaf buf x _ _ answer.1 answer.2 done
  obtain ⟨inside, _⟩ := List.getElem?_eq_some_iff.mp read
  exact ⟨stack_layout t, done, inside, read⟩

-- Independently replay the training partition. Record one entry per
-- occurrence of row i in the slices reaching leaves, not just the last
-- assignment. Both child slices are processed at every branch.
def visits (x : Nat → Row) (i base : Nat) (rows : List Nat) :
    Tree α → Option (List (Nat × α))
  | .leaf v => some (List.replicate (rows.count i) (base, v))
  | .branch c l r => do
    let (a, b) ← scan (fun j => c.left (x j)) rows.length 0 0 rows
    let first ← visits x i (base+1) a l
    let second ← visits x i (base+1+l.nodes) b r
    return first ++ second

theorem training_visits (t : Tree α) (x : Nat → Row) (i base : Nat) (rows : List Nat) :
    visits x i base rows t = some (List.replicate (rows.count i) (locate (x i) base t)) := by
  induction t generalizing base rows with
  | leaf => rfl
  | branch c l r il ir =>
    obtain ⟨right, run, perm⟩ := in_place_partition (fun j => c.left (x j)) rows
    have count (f : Nat → Bool) :
        (rows.filter f).count i = if f i then rows.count i else 0 := by
      split
      next h => exact List.count_filter h
      next h => exact List.count_eq_zero_of_not_mem (by simp [h])
    simp only [visits, run, Option.bind_eq_bind, Option.bind_some, il, ir,
      perm.count_eq i, count, locate]
    cases c.left (x i) <;> simp

-- Active IDs are the original row indices of positive weight. A zero
-- weight row has no training contribution, but it can still be queried.
theorem fit_apply (t : Tree α) (x : Nat → Row) (n i : Nat) (inside : i < n)
    (active : Nat → Bool) :
    let rows := (List.range n).filter active
    ∃ buf depth id v, grow t.nodes [(t, 0, none)] [] 0 = some (buf, depth) ∧
      walk buf (x i) (depth+1) 0 = some (id, v) ∧ buf[id]? = some (.leaf v) ∧
      visits x i 0 rows t = some (if active i then [(id, v)] else []) := by
  intro rows
  obtain ⟨built, run, _, read⟩ := flat_traversal t (x i)
  refine ⟨_, _, _, _, built, run, read, ?_⟩
  have once : rows.Nodup := List.nodup_range.filter _
  rw [training_visits, once.count]
  cases h : active i <;> simp [rows, inside, h]

-- Boosting updates leaf values by flat node ID after fitting the cuts.
-- Values may change arbitrarily; neither the ID nor the path changes.
def replace (f : Nat → α → α) (base : Nat) : Tree α → Tree α
  | .leaf v => .leaf (f base v)
  | .branch c l r => .branch c (replace f (base+1) l) (replace f (base+1+l.nodes) r)

theorem leaf_update (t : Tree α) (f : Nat → α → α) (x : Row) (base : Nat) :
    let answer := locate x base t
    (replace f base t).nodes = t.nodes ∧
      locate x base (replace f base t) = (answer.1, f answer.1 answer.2) := by
  induction t generalizing base with
  | leaf => exact ⟨rfl, rfl⟩
  | branch c l r il ir =>
    simp only [replace, Tree.nodes, locate, (il _).1, (ir _).1, (il _).2, (ir _).2]
    cases h : c.left x <;> simp

end TreeRouting
