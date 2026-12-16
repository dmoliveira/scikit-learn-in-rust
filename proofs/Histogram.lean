import Baselines
import BitMasks
import TreeRouting

namespace Histogram

open TreeRouting

-- Ranks preserve the numeric ordering of observed f64 values (including
-- both infinities) and cuts. An absent reading is NaN; an absent numerical
-- cut is the extra +∞ threshold used for missingness. Cuts may coincide
-- after clipping. No assumption on how the cut estimates were computed.
def bin (cuts : List Int) : Option Int → Nat
  | none => 255
  | some v => cuts.findIdx (fun t => decide (v ≤ t))

theorem observed_bin (cuts : List Int) (sorted : cuts.Pairwise (· ≤ ·)) (v : Int) :
    bin cuts (some v) = (cuts.filter (fun t => decide (t < v))).length := by
  induction cuts with
  | nil => simp [bin]
  | cons a cuts ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.mp sorted
    by_cases h : v ≤ a
    · have empty : (cuts.filter (fun t => decide (t < v))) = [] := by
        apply List.filter_eq_nil_iff.mpr
        intro t ht
        simp [Int.le_trans h (first t ht)]
      simp [bin, List.findIdx_cons, h, Int.not_lt.mpr h, empty]
    · simpa [bin, List.findIdx_cons, h, Int.not_le.mp h] using ih rest

theorem byte_bin (cuts : List Int) (cap : cuts.length < 255) (x : Option Int) :
    (BitVec.ofNat 8 (bin cuts x)).toNat = bin cuts x ∧
    (bin cuts x = 255 ↔ x = none) ∧ (x.isSome → bin cuts x ≤ cuts.length) := by
  cases x with
  | none => simp [bin]
  | some v =>
    have bound : bin cuts (some v) ≤ cuts.length := List.findIdx_le_length
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
    simp [bound, show bin cuts (some v) ≠ 255 by omega]

def binLeft (cuts : List Int) (j : Nat) (missingLeft : Bool) (x : Option Int) :=
  decide (bin cuts x ≤ j) || (bin cuts x == 255 && missingLeft)

private theorem threshold (cuts : List Int) (sorted : cuts.Pairwise (· ≤ ·))
    (j : Nat) (v : Int) :
    decide (bin cuts (some v) ≤ j) = goesLeft cuts[j]? false (some v) := by
  induction cuts generalizing j with
  | nil => simp [bin, goesLeft]
  | cons a cuts ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.mp sorted
    cases j with
    | zero => simp [bin, List.findIdx_cons, goesLeft]
    | succ j =>
      by_cases h : v ≤ a
      · cases read : cuts[j]? with
        | none => simp [bin, List.findIdx_cons, h, goesLeft, read]
        | some t =>
          have higher := Int.le_trans h (first t (List.mem_of_getElem? read))
          simp [bin, List.findIdx_cons, h, goesLeft, read, higher]
      · rw [List.getElem?_cons_succ, ← ih rest j]
        apply Bool.eq_iff_iff.mpr
        rw [decide_eq_true_eq, decide_eq_true_eq]
        simp [bin, List.findIdx_cons, h]

theorem bin_cut (cuts : List Int) (sorted : cuts.Pairwise (· ≤ ·)) (cap : cuts.length < 255)
    (j : Nat) (valid : j ≤ cuts.length) (missingLeft : Bool) (x : Option Int) :
    binLeft cuts j missingLeft x = goesLeft cuts[j]? missingLeft x := by
  cases x with
  | none => simp [binLeft, bin, goesLeft, show ¬255 ≤ j by omega]
  | some v =>
    have observed : bin cuts (some v) ≠ 255 := by simp [(byte_bin cuts cap (some v)).2.1]
    simp only [binLeft, threshold cuts sorted, beq_eq_false_iff_ne.mpr observed,
      Bool.false_and, Bool.or_false]
    rfl

-- Growth scores prefix j with the chosen missing direction. If there are
-- no higher observations in this node it promotes j to the open-ended bin.
-- If no NaNs reached the node it installs a count-based default instead.
theorem saved_split (cuts : List Int) (sorted : cuts.Pairwise (· ≤ ·)) (cap : cuts.length < 255)
    (j : Nat) (valid : j ≤ cuts.length) (moveMissing : Bool) (xs : List (Option Int))
    (right : ∃ x ∈ xs, binLeft cuts j moveMissing x = false) :
    let p := binLeft cuts j moveMissing
    let higher := xs.countP (fun x => x.isSome && !p x)
    let missing := xs.countP Option.isNone
    let last := if higher = 0 then cuts.length else j
    let left := xs.countP p
    let dir := if missing = 0 then decide (left > xs.length - left) else moveMissing
    (∀ x ∈ xs, goesLeft cuts[last]? dir x = p x) ∧
    (higher = 0 → ∀ x, goesLeft cuts[last]? dir x = x.isSome) := by
  intro p higher missing last left dir
  have seen (hx : none ∈ xs) : dir = moveMissing := by
    have nz : missing ≠ 0 := fun h => List.countP_eq_zero.mp h none hx rfl
    simp [dir, nz]
  have absent : p none = moveMissing := by
    simp [p, bin_cut cuts sorted cap j valid, goesLeft]
  by_cases h : higher = 0
  · have upper (v : Int) (hv : some v ∈ xs) : p (some v) = true := by
      simpa using List.countP_eq_zero.mp h (some v) hv
    have no : dir = false := by
      obtain ⟨x, hx, hr⟩ := right
      cases x with
      | none => exact (seen hx).trans (absent.symm.trans hr)
      | some v => exact Bool.noConfusion ((upper v hx).symm.trans hr)
    have only (x : Option Int) : goesLeft cuts[last]? dir x = x.isSome := by
      cases x <;> simp [last, h, goesLeft, no]
    refine ⟨?_, fun _ => only⟩
    intro x hx
    rw [only]
    cases x with
    | none => exact no.symm.trans ((seen hx).trans absent.symm)
    | some v => exact (upper v hx).symm
  · refine ⟨?_, fun bad => False.elim (h bad)⟩
    intro x hx
    rw [show last = j by simp [last, h], show p x = _ from bin_cut cuts sorted cap j valid _ x]
    cases x with
    | none => rw [seen hx]
    | some _ => rfl

abbrev Word := BitVec 64

def active (n : Nat) := BitVec.allOnes 64 >>> (64 - n)

theorem active_rows (n i : Nat) (live : 0 < n) (fits : n ≤ 64) :
    64 - n < 64 ∧ (active n).getLsbD i = decide (i < n) := by
  rw [active, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes]
  refine ⟨by omega, Bool.eq_iff_iff.mpr ?_⟩
  simp only [decide_eq_true_eq]
  omega

def pack (xs : List Row) (c : Cut) : Word :=
  xs.reverse.foldl (fun bits x => (bits <<< 1) ||| if c.left x then 1#64 else 0#64) 0#64

theorem packed_decision (xs : List Row) (c : Cut) (i : Nat) (inside : i < 64) :
    (pack xs c).getLsbD i = (xs[i]?.map c.left).getD false := by
  unfold pack
  rw [List.foldl_reverse]
  induction xs generalizing i with
  | nil => simp
  | cons x xs ih =>
    cases i with
    | zero => cases h : c.left x <;> simp [h]
    | succ i =>
      have smaller : i < 64 := by omega
      cases h : c.left x <;> simpa [h, inside, smaller] using ih i smaller

-- BTreeMap associates (feature, threshold bits, missing direction) with
-- the next free slot on first use. Table order here is *slot* order.
abbrev Key := Nat × BitVec 64 × Bool

def cut (decode : BitVec 64 → Option Int) (k : Key) : Cut :=
  ⟨k.1, decode k.2.1, k.2.2⟩

def intern (table : List Key) : List Key → List Key × List Nat
  | [] => (table, [])
  | k :: ks =>
    let rest := intern (if k ∈ table then table else table ++ [k]) ks
    (rest.1, table.idxOf k :: rest.2)

def readSlots (f : Key → Word) (plan : List Key × List Nat) :=
  plan.2.mapM (fun i => (plan.1.map f)[i]?)

theorem split_slots (f : Key → Word) (table keys : List Key) (unique : table.Nodup) :
    let plan := intern table keys
    table <+: plan.1 ∧ plan.1.Nodup ∧ readSlots f plan = some (keys.map f) := by
  induction keys generalizing table with
  | nil => simp [intern, unique, readSlots]
  | cons k ks ih =>
    let added := if k ∈ table then table else table ++ [k]
    have step : table <+: added ∧ added.Nodup ∧ added[table.idxOf k]? = some k := by
      by_cases old : k ∈ table
      · have lt := List.idxOf_lt_length_iff.mpr old
        simp [added, old, unique, List.getElem?_eq_getElem lt, List.getElem_idxOf]
      · have next : (table ++ [k]).Nodup := by
          simpa [List.nodup_append, unique] using (show ∀ a ∈ table, a ≠ k from
            fun a ha eq => old (eq ▸ ha))
        simp [added, old, next, List.idxOf_eq_length old]
    obtain ⟨extendsTable, good, reads⟩ := ih added step.2.1
    obtain ⟨inside, hit⟩ := List.getElem?_eq_some_iff.mp step.2.2
    have slot : (intern added ks).1[table.idxOf k]? = some k :=
      List.getElem?_eq_some_iff.mpr ⟨_, (extendsTable.getElem inside).symm.trans hit⟩
    refine ⟨step.1.trans extendsTable, good, ?_⟩
    unfold readSlots at reads ⊢
    have hitMask : ((intern added ks).1.map f)[table.idxOf k]? = some (f k) := by
      rw [List.getElem?_map, slot]; rfl
    dsimp only [added] at reads hitMask
    simp only [intern, List.mapM_cons, hitMask, reads, List.map_cons]
    rfl

-- A flat scan visits parents before children, but the two subtrees
-- need not occupy consecutive slices (growth is best first). Describe
-- the layout by the pending subtree at each live scratch address.
inductive Op where
  | leaf (id : Nat)
  | split (id : Nat) (key : Key) (left : Nat)

def keys : List Op → List Key
  | [] => []
  | .leaf _ :: rest => keys rest
  | .split _ k _ :: rest => k :: keys rest

abbrev Job := Nat × Tree Nat

inductive Layout (decode : BitVec 64 → Option Int) : List Job → List Op → Prop where
  | done : Layout decode [] []
  | leaf {jobs rest id ops}
      (next : jobs.Perm ((id, .leaf id) :: rest))
      (tail : Layout decode rest ops) :
      Layout decode jobs (.leaf id :: ops)
  | split {jobs rest id k left l r ops}
      (next : jobs.Perm ((id, .branch (cut decode k) l r) :: rest))
      (fresh : ∀ job ∈ rest, job.1 ≠ left ∧ job.1 ≠ left + 1)
      (tail : Layout decode ((left, l) :: (left+1, r) :: rest) ops) :
      Layout decode jobs (.split id k left :: ops)

def Op.id : Op → Nat
  | .leaf i | .split i _ _ => i

-- Abstract away only which pending leaf wins the heap comparison and
-- which split is fitted. As in grow, replace that leaf in place and append
-- its two children. In particular a later split can use a smaller ID.
inductive Grown : List Op → Prop where
  | root : Grown [.leaf 0]
  | grow {ops i} (prev : Grown ops) (hit : ops[i]? = some (.leaf i)) (k : Key) :
      Grown (ops.set i (.split i k ops.length) ++ [.leaf ops.length, .leaf (ops.length+1)])

section Growth

variable {d : BitVec 64 → Option Int} {jobs : List Job} {ops : List Op}

private theorem reorder (layout : Layout d jobs ops) {other : List Job}
    (same : other.Perm jobs) : Layout d other ops := by
  cases layout with
  | done => rw [same.eq_nil]; exact .done
  | leaf next tail => exact .leaf (same.trans next) tail
  | split next fresh tail => exact .split (same.trans next) fresh tail

private theorem pending (layout : Layout d jobs ops) :
    ∀ job ∈ jobs, job.1 ∈ ops.map Op.id := by
  induction layout with
  | done => simp
  | leaf next _ ih =>
    intro job hj
    rcases List.mem_cons.mp (next.mem_iff.mp hj) with rfl | h
    · simp [Op.id]
    · exact List.mem_cons_of_mem _ (ih _ h)
  | split next _ _ ih =>
    intro job hj
    rcases List.mem_cons.mp (next.mem_iff.mp hj) with rfl | h
    · simp [Op.id]
    · exact List.mem_cons_of_mem _ (ih _ (by simp [h]))

def graft (i n : Nat) (c : Cut) : Tree Nat → Tree Nat
  | .leaf j => if j = i then .branch c (.leaf n) (.leaf (n+1)) else .leaf j
  | .branch key l r => .branch key (graft i n c l) (graft i n c r)

def updateJob (i n : Nat) (c : Cut) (job : Job) : Job := (job.1, graft i n c job.2)

private theorem fresh_map (i n : Nat) (c : Cut) {rest : List Job} {left : Nat}
    (fresh : ∀ job ∈ rest, job.1 ≠ left ∧ job.1 ≠ left+1) :
    ∀ job ∈ rest.map (updateJob i n c), job.1 ≠ left ∧ job.1 ≠ left+1 := by
  intro job hj
  obtain ⟨j, h, rfl⟩ := List.mem_map.mp hj
  exact fresh j h

-- Past the replaced instruction the two new jobs must survive untouched
-- until the end of the old buffer. All other slots are below n.
private theorem append_children (layout : Layout d jobs ops) (i n : Nat) (c : Cut)
    (bounds : ∀ j ∈ ops.map Op.id, j < n) (past : i ∉ ops.map Op.id) :
    Layout d (jobs.map (updateJob i n c) ++ [(n, .leaf n), (n+1, .leaf (n+1))])
      (ops ++ [.leaf n, .leaf (n+1)]) := by
  induction layout with
  | done => exact .leaf (.refl _) (.leaf (.refl _) .done)
  | @leaf jobs rest id ops next _ ih =>
    simp only [List.map_cons, Op.id, List.mem_cons, not_or] at past
    have perm := (next.map (updateJob i n c)).append_right
      [(n, Tree.leaf n), (n+1, Tree.leaf (n+1))]
    rw [List.map_cons, show updateJob i n c (id, .leaf id) = (id, .leaf id) by
      simp [updateJob, graft, Ne.symm past.1], List.cons_append] at perm
    exact .leaf perm (ih (fun j hj => bounds j (List.mem_cons_of_mem _ hj)) past.2)
  | @split jobs rest id k left l r ops next fresh tail ih =>
    have bound : ∀ j ∈ ops.map Op.id, j < n :=
      fun j hj => bounds j (List.mem_cons_of_mem _ hj)
    have hi : left+1 < n := bound _ (pending tail (left+1, r) (by simp))
    refine .split ((next.map (updateJob i n c)).append_right _) ?_
      (ih bound (fun h => past (List.mem_cons_of_mem _ h)))
    intro job hj
    rcases List.mem_append.mp hj with h | h
    · exact fresh_map i n c fresh job h
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at h
      rcases h with rfl | rfl <;> simp only <;> omega

private theorem replace_leaf (layout : Layout d jobs ops) (i n : Nat) (k : Key)
    (bounds : ∀ j ∈ ops.map Op.id, j < n) (unique : (ops.map Op.id).Nodup)
    (pos : Nat) (hit : ops[pos]? = some (.leaf i)) :
    Layout d (jobs.map (updateJob i n (cut d k)))
      (ops.set pos (.split i k n) ++ [.leaf n, .leaf (n+1)]) := by
  induction layout generalizing pos with
  | done => simp at hit
  | @leaf jobs rest id ops next tail ih =>
    have bound : ∀ j ∈ ops.map Op.id, j < n :=
      fun j hj => bounds j (List.mem_cons_of_mem _ hj)
    obtain ⟨absent, distinct⟩ := List.nodup_cons.mp (by simpa only [List.map_cons, Op.id] using unique)
    have perm := next.map (updateJob i n (cut d k))
    rw [List.map_cons] at perm
    cases pos with
    | zero =>
      have eq : id = i := by simpa using hit
      subst id
      rw [show updateJob i n (cut d k) (i, .leaf i) =
        (i, .branch (cut d k) (.leaf n) (.leaf (n+1))) by simp [updateJob, graft]] at perm
      refine .split perm (fresh_map _ _ _ ?_) ?_
      · intro job hj
        have := bound _ (pending tail job hj)
        omega
      · exact reorder (append_children tail i n (cut d k) bound absent)
          (List.perm_append_comm (l₁ := [(n, Tree.leaf n), (n+1, Tree.leaf (n+1))]))
    | succ pos =>
      rw [List.getElem?_cons_succ] at hit
      have ne : id ≠ i := by
        intro eq
        subst id
        exact absent (List.mem_map_of_mem (List.mem_of_getElem? hit))
      rw [show updateJob i n (cut d k) (id, .leaf id) = (id, .leaf id) by
        simp [updateJob, graft, ne]] at perm
      exact .leaf perm (ih bound distinct pos hit)
  | @split jobs rest id key left l r ops next fresh _ ih =>
    cases pos with
    | zero => simp at hit
    | succ pos =>
      have bound : ∀ j ∈ ops.map Op.id, j < n :=
        fun j hj => bounds j (List.mem_cons_of_mem _ hj)
      have distinct : (ops.map Op.id).Nodup := (List.nodup_cons.mp unique).2
      exact .split (next.map (updateJob i n (cut d k))) (fresh_map _ _ _ fresh)
        (ih bound distinct pos hit)

theorem growth_layout (decode : BitVec 64 → Option Int) (code : List Op) (built : Grown code) :
    code.map Op.id = List.range code.length ∧ ∃ t, Layout decode [(0, t)] code := by
  induction built with
  | root => exact ⟨rfl, .leaf 0, .leaf (.refl _) .done⟩
  | @grow ops i _ hit k ih =>
    obtain ⟨numbered, t, layout⟩ := ih
    have bounds : ∀ j ∈ ops.map Op.id, j < ops.length := by simp [numbered]
    have unique : (ops.map Op.id).Nodup := by rw [numbered]; exact List.nodup_range
    refine ⟨?_, graft i ops.length (cut decode k) t,
      replace_leaf layout i ops.length k bounds unique i hit⟩
    have inside := (List.getElem?_eq_some_iff.mp hit).choose
    have same : (List.range ops.length).set i i = List.range ops.length := by
      obtain ⟨lt, eq⟩ := List.getElem?_eq_some_iff.mp (List.getElem?_range inside)
      have keep := List.set_getElem_self lt
      rw [eq] at keep
      exact keep
    simp only [List.map_append, List.map_set, Op.id, numbered, same, List.map_cons, List.map_nil,
      List.length_append, List.length_set, List.length_cons, List.length_nil]
    rw [List.range_succ, List.range_succ, List.append_assoc]
    rfl

end Growth

abbrev Scratch := Nat → Word

def children (a : Scratch) (id left : Nat) (mask : Word) : Scratch :=
  fun j => if j = left then a id &&& mask else
    if j = left + 1 then a id &&& ~~~mask else a j

-- Project the write log onto one row. The number of occurrences in
-- drain is the number of additions, so a repeated write is observable.
def writes (row id : Nat) (bits : Word) :=
  List.replicate ((BitMasks.drain 64 bits).count row) id

private theorem leaf_writes (row id : Nat) (bits : Word) (inside : row < 64) :
    writes row id bits = if bits.getLsbD row then [id] else [] := by
  have once := (List.nodup_range (n := 64)).filter bits.getLsbD
  rw [writes, BitMasks.drain_word, List.Nodup.count once]
  simp only [List.mem_filter, List.mem_range, inside, true_and]
  cases bits.getLsbD row <;> simp

-- A leaf does not consume a split slot. Keep the unconsumed suffix for
-- the following trees, failing on any attempt to read a nonexistent slot.
def scan (row : Nat) : List Op → Scratch → List Word → Option (List Nat × List Word)
  | [], _, ms => some ([], ms)
  | .leaf id :: ops, a, ms =>
    (scan row ops a ms).map (fun out => (writes row id (a id) ++ out.1, out.2))
  | .split _ _ _ :: _, _, [] => none
  | .split id _ left :: ops, a, m :: ms => scan row ops (children a id left m) ms

def compiled (xs : List Row) : Tree Nat → Baselines.MaskTree
  | .leaf id => .leaf id
  | .branch c l r => .split (pack xs c) (compiled xs l) (compiled xs r)

def visits (xs : List Row) (row : Nat) (a : Scratch) (job : Job) :=
  (compiled xs job.2).visits row (a job.1)

theorem flat_scan (decode : BitVec 64 → Option Int) (jobs : List Job) (ops : List Op)
    (layout : Layout decode jobs ops) (xs : List Row) (a : Scratch) (ms : List Word)
    (row : Nat) (inside : row < 64) :
    ∃ hits, scan row ops a ((keys ops).map (pack xs ∘ cut decode) ++ ms) = some (hits, ms) ∧
      hits.Perm (jobs.flatMap (visits xs row a)) := by
  induction layout generalizing a with
  | done => exact ⟨[], rfl, .nil⟩
  | @leaf jobs rest id ops next _ ih =>
    obtain ⟨hits, run, perm⟩ := ih a
    refine ⟨writes row id (a id) ++ hits, by rw [keys, scan, run]; rfl, ?_⟩
    apply List.Perm.trans _ (next.symm.flatMap_right _)
    rw [List.flatMap_cons, leaf_writes _ _ _ inside]
    exact perm.append_left _
  | @split jobs rest id k left l r ops next fresh _ ih =>
    let mask := pack xs (cut decode k)
    let a' := children a id left mask
    have same : rest.flatMap (visits xs row a') = rest.flatMap (visits xs row a) := by
      rw [List.flatMap_def, List.flatMap_def]
      congr 1
      apply List.map_congr_left
      intro job hj
      obtain ⟨lo, hi⟩ := fresh job hj
      simp [visits, a', children, lo, hi]
    obtain ⟨hits, run, perm⟩ := ih a'
    refine ⟨hits, ?_, ?_⟩
    · rw [keys, List.map_cons, List.cons_append, scan]
      exact run
    · apply List.Perm.trans _ (next.symm.flatMap_right _)
      rw [List.flatMap_cons, List.flatMap_cons, same] at perm
      rw [List.flatMap_cons]
      have lo : a' left = a id &&& mask := by simp [a', children]
      have hi : a' (left+1) = a id &&& ~~~mask := by simp [a', children]
      simpa only [visits, compiled, Baselines.MaskTree.visits, List.append_assoc, lo, hi,
        mask] using perm

def route (x : Row) : Tree Nat → Nat
  | .leaf id => id
  | .branch c l r => if c.left x then route x l else route x r

-- Unlike CART's preorder encoding, the two children are at left and
-- left+1. Return none if either the link or the read budget is invalid.
def jump (decode : BitVec 64 → Option Int) (code : List Op) (x : Row) : Nat → Nat → Option Nat
  | 0, _ => none
  | fuel+1, id =>
    match code[id]? with
    | none => none
    | some (.leaf _) => some id
    | some (.split _ k left) =>
      jump decode code x fuel (if (cut decode k).left x then left else left+1)

private theorem jump_route {d : BitVec 64 → Option Int} {jobs : List Job} {ops : List Op}
    (layout : Layout d jobs ops) (code : List Op) (x : Row)
    (indexed : ∀ op ∈ ops, code[op.id]? = some op) (fuel : Nat) (enough : ops.length ≤ fuel) :
    ∀ job ∈ jobs, jump d code x fuel job.1 = some (route x job.2) := by
  induction layout generalizing fuel with
  | done => simp
  | @leaf jobs rest id ops next _ ih =>
    intro job hj
    rw [List.length_cons] at enough
    rcases List.mem_cons.mp (next.mem_iff.mp hj) with rfl | h
    · have hit : code[id]? = some (.leaf id) := indexed _ (.head _)
      cases fuel with
      | zero => omega
      | succ fuel => simp [jump, hit, route]
    · exact ih (fun op ho => indexed op (.tail _ ho)) _ (by omega) job h
  | @split jobs rest id k left l r ops next _ _ ih =>
    intro job hj
    rw [List.length_cons] at enough
    have nextOp : ∀ op ∈ ops, code[op.id]? = some op := fun op ho => indexed op (.tail _ ho)
    rcases List.mem_cons.mp (next.mem_iff.mp hj) with rfl | h
    · have hit : code[id]? = some (.split id k left) := indexed _ (.head _)
      cases fuel with
      | zero => omega
      | succ fuel =>
        simp only [jump, hit, route]
        cases (cut d k).left x
        · exact ih nextOp fuel (by omega) (left+1, r) (by simp)
        · exact ih nextOp fuel (by omega) (left, l) (by simp)
    · exact ih nextOp _ (by omega) job (by simp [h])

private theorem scalar (xs : List Row) (t : Tree Nat) (row : Nat) (inside : row < 64)
    (x : Row) (atRow : xs[row]? = some x) :
    (compiled xs t).walk row = route x t := by
  induction t with
  | leaf => rfl
  | branch c l r il ir =>
    simp [compiled, Baselines.MaskTree.walk, packed_decision xs c row inside, atRow, route, il, ir]

-- One tree anywhere in a block, with arbitrary old scratch contents and
-- split keys from earlier and later trees. A live row contributes exactly
-- the scalar leaf. Padding contributes nothing, even on a root-only tree.
theorem packed_tree (decode : BitVec 64 → Option Int) (t : Tree Nat) (ops : List Op)
    (layout : Layout decode [(0, t)] ops) (before after : List Key) (old : Scratch)
    (xs : List Row) (live : 0 < xs.length) (fits : xs.length ≤ 64) (row : Nat) (inside : row < 64) :
    let a := fun j => if j = 0 then active xs.length else old j
    let f := pack xs ∘ cut decode
    let plan := intern [] (before ++ (keys ops ++ after))
    (readSlots f plan).bind (fun ms => scan row ops a (ms.drop before.length)) =
      some ((xs[row]?.map (fun x => route x t)).toList, after.map f) := by
  intro a f plan
  have lookup : readSlots f plan = some (before.map f ++ ((keys ops).map f ++ after.map f)) := by
    rw [show readSlots f plan = _ from (split_slots f [] _ (by simp)).2.2,
      List.map_append, List.map_append]
  have skip : (before.map f ++ ((keys ops).map f ++ after.map f)).drop before.length =
      (keys ops).map f ++ after.map f := by simp
  obtain ⟨hits, run, perm⟩ := flat_scan decode _ _ layout xs a (after.map f) row inside
  rw [lookup, Option.bind_some, skip, run]
  have dest : hits.Perm (if row < xs.length then [(compiled xs t).walk row] else []) := by
    simpa [visits, a, Baselines.histogram_mask_walk _ _ row inside,
      (active_rows xs.length row live fits).2] using perm
  by_cases here : row < xs.length
  · rw [ite_eq_left here] at dest
    have atRow := List.getElem?_eq_getElem here
    rw [dest.eq_singleton, scalar xs t row inside _ atRow, atRow]
    rfl
  · rw [ite_eq_right here] at dest
    rw [dest.eq_nil, List.getElem?_eq_none (Nat.le_of_not_gt here)]
    rfl

-- End to end: from the root and any sequence of leaf expansions, the
-- jump loop terminates, and the cached scan adds that leaf exactly once.
theorem growth_prediction (decode : BitVec 64 → Option Int) (code : List Op) (built : Grown code)
    (before after : List Key) (old : Scratch) (xs : List Row) (fits : xs.length ≤ 64)
    (row : Nat) (x : Row) (atRow : xs[row]? = some x) :
    let a := fun j => if j = 0 then active xs.length else old j
    let f := pack xs ∘ cut decode
    let plan := intern [] (before ++ (keys code ++ after))
    ∃ id, jump decode code x code.length 0 = some id ∧
      (readSlots f plan).bind (fun ms => scan row code a (ms.drop before.length)) =
        some ([id], after.map f) := by
  obtain ⟨numbered, t, layout⟩ := growth_layout decode code built
  have indexed : ∀ op ∈ code, code[op.id]? = some op := by
    intro op ho
    obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp ho
    have read := List.getElem?_range (List.getElem?_eq_some_iff.mp hit).choose
    rw [← numbered, List.getElem?_map, hit, Option.map_some] at read
    rw [Option.some.inj read, hit]
  have small := (List.getElem?_eq_some_iff.mp atRow).choose
  refine ⟨route x t, jump_route layout code x indexed _ (by omega) (0,t) (by simp), ?_⟩
  have run := packed_tree decode t code layout before after old xs (by omega) fits row (by omega)
  rw [atRow] at run
  exact run

-- Block boundaries need not coincide with boosting stages. Compare
-- the full stream of (iteration, class) updates, preserving their order
-- without any reassociation of floating-point addition.
def tile (size width b n : Nat) :=
  (List.range n).map (fun j => ((b * size + j) / width, (b * size + j) % width))

private theorem full_tiles (size width n : Nat) :
    (List.range n).flatMap (fun b => tile size width b size) =
      (List.range (n * size)).map (fun i => (i / width, i % width)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, ih, Nat.succ_mul, List.range_add]
    simp [tile, Function.comp_def]

theorem tree_order (width stages blocks tail : Nat) (positive : 0 < width)
    (count : blocks * 64 + tail = stages * width) :
    (List.range blocks).flatMap (fun b => tile 64 width b 64) ++ tile 64 width blocks tail =
      (List.range stages).flatMap (fun s => (List.range width).map (fun j => (s,j))) := by
  have stage (s : Nat) : tile width width s width =
      (List.range width).map (fun j => (s,j)) := by
    apply List.map_congr_left
    intro j hj
    have small := List.mem_range.mp hj
    rw [Nat.mul_comm s, Nat.mul_add_div positive, Nat.div_eq_of_lt small,
      Nat.mul_add_mod, Nat.mod_eq_of_lt small, Nat.add_zero]
  have scalarOrder := full_tiles width width stages
  simp only [stage] at scalarOrder
  rw [scalarOrder, ← count, List.range_add, List.map_append, full_tiles]
  simp [tile, Function.comp_def]

theorem score_cell (width n row b j : Nat) (positive : 0 < width) (live : row < n) :
    let col := (b * 64 + j) % width
    let addr := row * width + col
    addr < n * width ∧ addr / width = row ∧ addr % width = col := by
  intro col addr
  have small : col < width := Nat.mod_lt _ positive
  have room := Nat.mul_le_mul_right width live
  rw [Nat.succ_mul] at room
  unfold addr
  refine ⟨by omega, ?_, ?_⟩
  · rw [Nat.mul_comm row, Nat.mul_add_div positive, Nat.div_eq_of_lt small, Nat.add_zero]
  · rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt small]

end Histogram
