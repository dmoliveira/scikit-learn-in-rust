import Baselines

namespace CrossFit

open Baselines

structure Fold where
  train : List Nat
  test : List Nat

-- A row must have a unique destination within its test block as well
-- as a unique fold. Explicit CV plans need not satisfy this condition.
structure HeldOut (plan : Nat → Fold) (k row f : Nat) : Prop where
  bound : f < k
  excluded : row ∉ (plan f).train
  unique : (plan f).test.Nodup
  test : ∀ g < k, row ∈ (plan g).test ↔ g = f

def stratified (n : Nat) (ids : Nat → Nat) (f : Nat) : Fold :=
  let split := (List.range n).partition fun i => ids i != f
  ⟨split.1, split.2⟩

theorem stratified_holdout (n k row : Nat) (ids : Nat → Nat)
    (valid : ∀ i < n, ids i < k) (inside : row < n) :
    HeldOut (stratified n ids) k row (ids row) := by
  obtain ⟨bound, split⟩ := fold_partition n k row ids valid inside
  refine ⟨bound, fun h => (split (ids row)).1.mp h rfl, ?_, fun g _ => ?_⟩
  · simp only [stratified, List.partition_eq_filter_filter]
    exact List.nodup_range.filter _
  · exact (split g).2.trans eq_comm

def contiguous (n k f : Nat) : Fold :=
  let start := foldStart n k f
  let stop := foldStart n k (f + 1)
  ⟨List.range start ++ List.range' stop (n - stop), List.range' start (stop - start)⟩

theorem contiguous_holdout (n k row : Nat) (positive : 0 < k) (inside : row < n) :
    ∃ f, HeldOut (contiguous n k) k row f := by
  obtain ⟨f, bound, lo, hi, unique⟩ := fold_block_cover n k row positive inside
  have limit : foldStart n k (f+1) ≤ n := by
    calc
      _ ≤ foldStart n k k := Nat.add_le_add (Nat.mul_le_mul_right _ bound) (by omega)
      _ = n := (fold_boundaries n k positive).2.1
  refine ⟨f, bound, (fold_scatter _ _ _ _ lo hi limit).2.1, List.nodup_range', ?_⟩
  intro g _
  simp only [contiguous, List.mem_range'_1]
  constructor
  · intro h
    exact unique g h.1 (by omega)
  · rintro rfl
    omega

-- The flattened address j * width + c in stacking::place is in bounds
-- and cannot alias another member's block or another class column.
theorem member_column (members width j c : Nat) (member : j < members) (column : c < width) :
    j * width + c < members * width ∧
      ∀ b d, d < width → (b * width + d = j * width + c ↔ b = j ∧ d = c) := by
  have before (u v t : Nat) (h : u < v) (ht : t < width) : u * width + t < v * width := by
    have := Nat.mul_le_mul_right width h
    rw [Nat.succ_mul] at this
    omega
  refine ⟨before _ _ _ member column, ?_⟩
  intro b d hd
  constructor
  · intro eq
    have : b = j := by
      rcases Nat.lt_trichotomy b j with lt | same | gt
      · have := before b j d lt hd
        omega
      · exact same
      · have := before j b c gt column
        omega
    exact ⟨this, by subst b; omega⟩
  · rintro ⟨rfl, rfl⟩
    rfl

variable {α : Type}

-- Record *all* writes to a chosen matrix cell. Just looking at the final
-- value would miss a duplicate write or a missing write of zero. A block
-- is a list of predicted rows, each read at columns 0 .. width-1.
def place (width b row col : Nat) (test : List Nat) (block : List (Nat → α)) :=
  (List.range test.length).flatMap fun r =>
    (List.range width).flatMap fun d =>
      if test[r]? = some row ∧ b * width + d = col then
        (block[r]?.map fun values => values d).toList
      else []

-- Serial trainers visit every fold of a member before moving on. The
-- bounded fit visits every member on a shared fold. Full-data refits
-- produce inference models and have no writes to the training matrix.
def writes (byFold : Bool) (members k width row col : Nat) (plan : Nat → Fold)
    (block : Nat → Nat → List (Nat → α)) :=
  let visit := fun b g => place width b row col (plan g).test (block b g)
  if byFold then
    (List.range k).flatMap fun g => (List.range members).flatMap fun b => visit b g
  else
    (List.range members).flatMap fun b => (List.range k).flatMap (visit b)

private theorem only_one (n i : Nat) (visit : Nat → List α) (bound : i < n)
    (other : ∀ t < n, t ≠ i → visit t = []) :
    (List.range n).flatMap visit = visit i := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.flatMap_singleton]
    by_cases last : i = n
    · have empty : (List.range n).flatMap visit = [] := by
        refine List.flatMap_eq_nil_iff.mpr fun t ht => ?_
        have := List.mem_range.mp ht
        exact other t (by omega) (by omega)
      rw [empty, List.nil_append, last]
    · rw [other n (by omega) (by omega), List.append_nil]
      exact ih (by omega) fun t ht => other t (by omega)

variable {plan : Nat → Fold} {members k width row j c f : Nat}

private theorem isolate (held : HeldOut plan k row f) (member : j < members) (column : c < width)
    (byFold : Bool) (block : Nat → Nat → List (Nat → α)) :
    writes byFold members k width row (j * width + c) plan block =
      place width j row (j * width + c) (plan f).test (block j f) := by
  have miss (b g : Nat) (hg : g < k) (wrong : b ≠ j ∨ g ≠ f) :
      place width b row (j * width + c) (plan g).test (block b g) = [] := by
    refine List.flatMap_eq_nil_iff.mpr fun r _ => List.flatMap_eq_nil_iff.mpr fun d hd => ?_
    apply ite_eq_right
    rintro ⟨index, addr⟩
    have hg' := (held.test g hg).mp (List.mem_iff_getElem?.mpr ⟨r, index⟩)
    have hb := ((member_column _ _ _ _ member column).2 b d (List.mem_range.mp hd)).mp addr
    exact wrong.elim (· hb.1) (· hg')
  cases byFold <;> simp [writes]
  · rw [only_one _ j _ member]
    · exact only_one _ f _ held.bound fun g hg ne => miss j g hg (.inr ne)
    · exact fun b _ ne => List.flatMap_eq_nil_iff.mpr fun g hg =>
        miss b g (List.mem_range.mp hg) (.inl ne)
  · rw [only_one _ f _ held.bound]
    · exact only_one _ j _ member fun b _ ne => miss b f held.bound (.inl ne)
    · exact fun g hg ne => List.flatMap_eq_nil_iff.mpr fun b _ => miss b g hg (.inr ne)

-- No assumptions on the values, including ties and zeroes. At the
-- unique local row r, the successful predictor must supply a row v.
-- For a chain's held_out column, take members = width = 1.
theorem out_of_fold (held : HeldOut plan k row f) (member : j < members) (column : c < width)
    (block : Nat → Nat → List (Nat → α)) (shape : (block j f).length = (plan f).test.length) :
    row ∉ (plan f).train ∧ ∃ r : Nat, ∃ v : Nat → α,
      (plan f).test[r]? = some row ∧ (block j f)[r]? = some v ∧
      ∀ byFold, writes byFold members k width row (j * width + c) plan block = [v c] := by
  obtain ⟨r, hr, eq⟩ := List.mem_iff_getElem.mp ((held.test f held.bound).mpr rfl)
  have index : (plan f).test[r]? = some row := List.getElem?_eq_some_iff.mpr ⟨hr, eq⟩
  have fits : r < (block j f).length := by omega
  have value : (block j f)[r]? = some (block j f)[r] := List.getElem?_eq_some_iff.mpr ⟨fits, rfl⟩
  refine ⟨held.excluded, r, (block j f)[r], index, value, fun byFold => ?_⟩
  rw [isolate held member column, place, only_one _ r _ hr]
  · rw [only_one _ c _ column]
    · simp [index, value]
    · intro d hd ne
      apply ite_eq_right
      exact fun h => ne (((member_column _ _ _ _ member column).2 j d hd).mp h.2).2
  · intro t ht ne
    refine List.flatMap_eq_nil_iff.mpr fun d _ => ?_
    apply ite_eq_right
    exact fun h => ne (held.unique.eq_of_getElem?_eq ht (h.1.trans index.symm))

-- Pure batch prediction may use the entire held-out feature matrix,
-- but receives target values only in the training slice.
def predict {X Y : Type} (plan : Nat → Fold) (x : Nat → X) (y : Nat → Y)
    (fit : Nat → List (X × Y) → List X → List (Nat → α)) (b g : Nat) :=
  fit b ((plan g).train.map fun i => (x i, y i)) ((plan g).test.map x)

-- Fix the plan, features, encoding and pure learner. Changing this row's
-- target cannot change any of its training meta-features, even if we
-- switch loop order. Recomputing stratification can change the plan.
theorem held_out_target {X Y : Type} (held : HeldOut plan k row f)
    (member : j < members) (column : c < width) (x : Nat → X) (y z : Nat → Y)
    (fit : Nat → List (X × Y) → List X → List (Nat → α))
    (same : ∀ i, i ≠ row → y i = z i) (before after : Bool) :
    writes before members k width row (j * width + c) plan (predict plan x y fit) =
    writes after members k width row (j * width + c) plan (predict plan x z fit) := by
  have targets : ((plan f).train.map fun i => (x i, y i)) =
      ((plan f).train.map fun i => (x i, z i)) := by
    apply List.map_congr_left
    intro i hi
    rw [same i (fun eq => held.excluded (eq ▸ hi))]
  rw [isolate held member column, isolate held member column]
  simp only [predict, targets]

-- A design is a list of columns. The value fed to the next step may
-- differ from the one requested for output (e.g. margins vs labels).
-- Index feed by original target and report by step and original target.
def extend (feed : Nat → List α → α) (z : List α) (target : Nat) :=
  z ++ [feed target z]

def chainWrites {β : Type} (feed : Nat → List α → α) (report : Nat → Nat → List α → β)
    (col : Nat) : List Nat → Nat → List α → List β
  | [], _, _ => []
  | target :: rest, step, z =>
    (if target = col then [report step target z] else []) ++
      chainWrites feed report col rest (step + 1)
        (if rest.isEmpty then z else extend feed z target)

-- For any valid permutation, exactly one step writes output j. Its
-- design contains the input and one feature per preceding target.
-- The requested readout has no influence on this design.
theorem chain_prefix {β : Type} (n j : Nat) (order : List Nat)
    (perm : order.Perm (List.range n)) (valid : j < n)
    (x : List α) (feed : Nat → List α → α) :
    ∃ prior later, order = prior ++ j :: later ∧ j ∉ prior ∧
      let z := prior.foldl (extend feed) x
      x <+: z ∧ z.length = x.length + prior.length ∧
        ∀ report : Nat → Nat → List α → β,
          chainWrites feed report j order 0 x = [report prior.length j z] := by
  obtain ⟨prior, later, eq⟩ := List.append_of_mem (perm.mem_iff.mpr (List.mem_range.mpr valid))
  subst order
  obtain ⟨_, rest, disjoint⟩ := List.nodup_append.mp (perm.symm.nodup List.nodup_range)
  have missing : j ∉ prior := fun h => disjoint j h j List.mem_cons_self rfl
  have design (ids : List Nat) (z : List α) :
      z <+: ids.foldl (extend feed) z ∧
        (ids.foldl (extend feed) z).length = z.length + ids.length := by
    induction ids generalizing z with
    | nil => simp
    | cons a ids ih =>
      obtain ⟨pre, size⟩ := ih (extend feed z a)
      refine ⟨(List.prefix_append z _).trans pre, ?_⟩
      rw [List.foldl_cons, size]
      simp [extend, Nat.add_comm, Nat.add_left_comm]
  refine ⟨prior, later, rfl, missing, (design prior x).1, (design prior x).2, ?_⟩
  intro report
  have skip (ids : List Nat) (step : Nat) (z : List α) (absent : j ∉ ids) :
      chainWrites feed report j ids step z = [] := by
    induction ids generalizing step z with
    | nil => rfl
    | cons a ids ih =>
      obtain ⟨ne, tail⟩ := not_or.mp (mt List.mem_cons.mpr absent)
      simp [chainWrites, Ne.symm ne, ih _ _ tail]
  have run (ids : List Nat) (step : Nat) (z : List α) (absent : j ∉ ids) :
      chainWrites feed report j (ids ++ j :: later) step z =
        [report (step + ids.length) j (ids.foldl (extend feed) z)] := by
    induction ids generalizing step z with
    | nil => simp [chainWrites, skip later _ _ (List.nodup_cons.mp rest).1]
    | cons a ids ih =>
      obtain ⟨ne, tail⟩ := not_or.mp (mt List.mem_cons.mpr absent)
      simp [chainWrites, Ne.symm ne, ih _ _ tail, Nat.add_comm, Nat.add_left_comm]
  simpa using run prior 0 x missing

end CrossFit
