import ClassColumns
import SplitSnapshots

namespace TargetSplits

open CrossFit ClassColumns

-- An external pair has passed the side checks, with a Boolean mask
-- decoded to the positions of its true cells. Repeated integer indices
-- are still possible. Python marks both sides in a fresh bitmap.
def mark (seen : Nat → Bool) (i j : Nat) := if i = j then true else seen j
def bitmap (q : Fold) := q.test.foldl mark (q.train.foldl mark fun _ => false)

def complete (n : Nat) (q : Fold) :=
  q.train.length + q.test.length == n && (List.range n).all (bitmap q)

theorem marked (q : Fold) (i : Nat) : bitmap q i = true ↔ i ∈ q.train ++ q.test := by
  have step (xs : List Nat) (seen : Nat → Bool) :
      xs.foldl mark seen i = true ↔ i ∈ xs ∨ seen i = true := by
    induction xs generalizing seen with
    | nil => simp
    | cons j xs ih =>
      rw [List.foldl_cons, ih, List.mem_cons, mark]
      grind
  simp [bitmap, step, or_comm]

theorem pair_iff (n : Nat) (q : Fold) :
    complete n q ↔ (q.train ++ q.test).Perm (List.range n) := by
  simp only [complete, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
    List.mem_range, marked, ← coverage_iff, List.length_append]

-- Prefixes are indexed by the number of pairs read so far. Unlike the
-- final plan, a good prefix can leave validation slots untouched.
def Complement (n : Nat) (q : Fold) :=
  q.train ≠ [] ∧ q.test ≠ [] ∧ (q.train ++ q.test).Perm (List.range n)

def Prefix (n : Nat) (p : Nat → Fold) (k : Nat) :=
  (∀ f < k, Complement n (p f)) ∧ (tests p k).Nodup

def Partition (n : Nat) (p : Nat → Fold) (k : Nat) :=
  0 < k ∧ (∀ f < k, Complement n (p f)) ∧ (tests p k).Perm (List.range n)

variable {p : Nat → Fold} {k n i f : Nat} {d : Nat → Nat}

private theorem append_test (p : Nat → Fold) (k : Nat) :
    tests p (k+1) = tests p k ++ (p k).test := by simp [tests, List.range_succ]

private theorem in_rows (valid : ∀ f < k, Complement n (p f)) :
    tests p k ⊆ List.range n := by
  intro i hi
  obtain ⟨f, hf, hit⟩ := List.mem_flatMap.mp hi
  exact (valid f (List.mem_range.mp hf)).2.2.subset (List.mem_append_right _ hit)

theorem prefix_bound (ok : Prefix n p k) : k ≤ (tests p k).length ∧ (tests p k).length ≤ n := by
  refine ⟨?_, by simpa using ok.2.length_le_of_subset (in_rows ok.1)⟩
  induction k with
  | zero => omega
  | succ k ih =>
    obtain ⟨prev, last⟩ := Nat.forall_lt_succ_right.mp ok.1
    have unique := ok.2
    rw [append_test] at unique ⊢
    have := ih ⟨prev, (List.nodup_append.mp unique).1⟩
    have := List.length_pos_iff.mpr last.2.1
    rw [List.length_append]
    omega

-- Store an unsigned ID directly. n is a valid sentinel even if the
-- generator tries to supply more than n folds: no successful prefix
-- can hold over n IDs, and the next step must fail before writing n.
def ids (n : Nat) (p : Nat → Fold) (k i : Nat) := (owner p k i).getD n

theorem sentinel (ok : Prefix n p k) (i : Nat) :
    ids n p k i = n ↔ i ∉ tests p k := by
  rw [ids, ← (fold_stamp p k i).1]
  cases hit : owner p k i with
  | none => simp
  | some f =>
    obtain ⟨lo, hi⟩ := prefix_bound ok
    have lt := Nat.lt_of_lt_of_le (owner_before hit) (Nat.le_trans lo hi)
    simp [Nat.ne_of_lt lt]

def check (n : Nat) (q : Fold) (d : Nat → Nat) :=
  !q.train.isEmpty && !q.test.isEmpty && complete n q && q.test.all (fun i => d i == n)

theorem next_pair (ok : Prefix n p k) :
    check n (p k) (ids n p k) ↔ Prefix n p (k+1) := by
  simp only [check, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    pair_iff, List.all_eq_true, beq_iff_eq, sentinel ok, Prefix, Nat.forall_lt_succ_right,
    append_test, List.nodup_append]
  constructor
  · rintro ⟨⟨⟨a, b⟩, both⟩, fresh⟩
    have each := (List.nodup_append.mp (both.symm.nodup List.nodup_range)).2.1
    refine ⟨⟨ok.1, a, b, both⟩, ok.2, each, ?_⟩
    exact fun i hi j hj eq => fresh j hj (eq ▸ hi)
  · rintro ⟨⟨_, a, b, both⟩, _, _, apart⟩
    exact ⟨⟨⟨a, b⟩, both⟩, fun i hi earlier => apart i earlier i hi rfl⟩

-- Run the prefix before requesting another pair. Only one ID vector
-- survives a successful step. A failure skips every subsequent check.
def scan (n : Nat) (p : Nat → Fold) : Nat → Option (Nat → Nat)
  | 0 => some (fun _ => n)
  | k+1 => (scan n p k).bind fun d =>
    if check n (p k) d then some (fun i => if i ∈ (p k).test then k else d i) else none

theorem rejected_suffix (bad : scan n p k = none) (extra : Nat) :
    scan n p (k+extra) = none := by
  induction extra with
  | zero => exact bad
  | succ extra ih => rw [Nat.add_succ, scan, ih]; rfl

theorem scanned (n : Nat) (p : Nat → Fold) (k : Nat) (d : Nat → Nat) :
    scan n p k = some d ↔ Prefix n p k ∧ d = ids n p k := by
  induction k generalizing d with
  | zero => simp [scan, Prefix, tests, funext_iff, ids, owner, eq_comm]
  | succ k ih =>
    rw [scan]
    cases prev : scan n p k with
    | none =>
      have impossible : ¬Prefix n p (k+1) := by
        intro ok
        have unique := ok.2
        rw [append_test] at unique
        have h : Prefix n p k :=
          ⟨fun f hf => ok.1 f (by omega), (List.nodup_append.mp unique).1⟩
        rw [(ih _).mpr ⟨h, rfl⟩] at prev
        contradiction
      simp [impossible]
    | some a =>
      obtain ⟨valid, rfl⟩ := (ih a).mp prev
      have update : (fun i => if i ∈ (p k).test then k else ids n p k i) = ids n p (k+1) := by
        funext i
        simp only [ids, owner]
        split <;> rfl
      rw [Option.bind_some, update, ← next_pair valid]
      by_cases good : check n (p k) (ids n p k) <;> simp [good, eq_comm]

def assign (n : Nat) (p : Nat → Fold) (k : Nat) :=
  (scan n p k).bind fun d =>
    if k != 0 && (List.range n).all (fun i => d i != n) then some d else none

theorem assigned (n : Nat) (p : Nat → Fold) (k : Nat) (d : Nat → Nat) :
    assign n p k = some d ↔ Partition n p k ∧ d = ids n p k := by
  have before (h : Partition n p k) : Prefix n p k :=
    ⟨h.2.1, h.2.2.symm.nodup List.nodup_range⟩
  rw [assign]
  cases done : scan n p k with
  | none =>
    have impossible : ¬Partition n p k := fun h => by
      rw [(scanned ..).mpr ⟨before h, rfl⟩] at done
      contradiction
    simp [impossible]
  | some a =>
    obtain ⟨ok, rfl⟩ := (scanned ..).mp done
    have full : (∀ i < n, i ∈ tests p k) ↔ (tests p k).Perm (List.range n) := by
      rw [List.perm_ext_iff_of_nodup ok.2 List.nodup_range]
      exact ⟨fun h i => ⟨fun hi => in_rows ok.1 hi, fun hi => h i (List.mem_range.mp hi)⟩,
        fun h i hi => (h i).mpr (List.mem_range.mpr hi)⟩
    have final : (k != 0 && (List.range n).all (fun i => ids n p k i != n)) ↔ Partition n p k := by
      simp [sentinel ok, full, Partition, ← Nat.pos_iff_ne_zero]
      exact fun _ _ => ok.1
    rw [Option.bind_some]
    by_cases good : Partition n p k <;> simp [final, good, eq_comm]

-- Connecting the two ownership checks lets the same holdout result
-- apply to stacking and to the stronger complementary encoder rule.
theorem stack (ok : Partition n p k) : Accepted p k n := by
  refine (stack_partition ..).mpr ⟨ok.2.2, ?_⟩
  intro f hf i train test
  have unique := (ok.2.1 f hf).2.2.symm.nodup List.nodup_range
  exact (List.nodup_append.mp unique).2.2 i train i test rfl

theorem assigned_holdout (done : assign n p k = some d) (hi : i < n) :
    HeldOut p k i (d i) := by
  obtain ⟨ok, rfl⟩ := (assigned ..).mp done
  obtain ⟨g, held⟩ := stack_holdout (stack ok) hi
  have same (t : Nat) (past : g < t) (limit : t ≤ k) : owner p t i = some g := by
    induction t with
    | zero => omega
    | succ t ih =>
      simp only [owner, held.test t (by omega)]
      split
      · congr 1
      · exact ih (by omega) (by omega)
  rw [ids, same k held.bound (Nat.le_refl _), Option.getD_some]
  exact held

theorem membership (done : assign n p k = some d) (hf : f < k) (i : Nat) :
    (i ∈ (p f).test ↔ i < n ∧ d i = f) ∧
    (i ∈ (p f).train ↔ i < n ∧ d i ≠ f) := by
  have ok := (assigned ..).mp done
  have both := (ok.1.2.1 f hf).2.2
  have cover := both.mem_iff (a := i)
  rw [List.mem_append, List.mem_range] at cover
  have disjoint := (List.nodup_append.mp (both.symm.nodup List.nodup_range)).2.2
  by_cases hi : i < n
  · have same := (assigned_holdout done hi).test f hf
    grind
  · grind

theorem validation_id (done : assign n p k = some d) (hf : f < k) :
    ∃ i < n, d i = f := by
  obtain ⟨i, hit⟩ := List.exists_mem_of_ne_nil _ (((assigned ..).mp done).1.2.1 f hf).2.1
  exact ⟨i, (membership done hf i).1.mp hit⟩

-- TargetEncoder::partition checks that IDs are below n, that every
-- position through the maximum occurs, and that there are at least two.
theorem native_ids (done : assign n p k = some d) :
    let labels := (List.range n).map d
    labels.length = n ∧ 2 ≤ k ∧ k ≤ n ∧ labels.max? = some (k-1) ∧
      ∀ f, f ∈ labels ↔ f < k := by
  intro labels
  have ok := ((assigned ..).mp done).1
  obtain ⟨i, hit⟩ := List.exists_mem_of_ne_nil _ (ok.2.1 0 ok.1).1
  obtain ⟨hi, other⟩ := (membership done ok.1 i).2.mp hit
  have atLeast := (assigned_holdout done hi).bound
  have bound := prefix_bound (show Prefix n p k from ⟨ok.2.1, ok.2.2.symm.nodup List.nodup_range⟩)
  have present (f : Nat) : f ∈ labels ↔ f < k := by
    simp only [labels, List.mem_map, List.mem_range]
    refine ⟨?_, validation_id done⟩
    rintro ⟨j, hj, rfl⟩
    exact (assigned_holdout done hj).bound
  refine ⟨by simp [labels], by omega, by omega, List.max?_eq_some_iff.mpr ?_, present⟩
  exact ⟨(present _).mpr (by omega), fun j hj => by have := (present j).mp hj; omega⟩

-- The converse is constructive. Filtering original row numbers by a
-- checked ID array gives an explicit plan in ascending row order. Only
-- positions outside the array need the reader's default value n.
theorem reconstruct (hk : 2 ≤ k) (valid : ∀ i < n, d i < k)
    (full : ∀ f < k, ∃ i < n, d i = f) :
    assign n (stratified n d) k = some (fun i => if i < n then d i else n) := by
  let parts := stratified n d
  have both (g : Nat) (a : Nat) : (a ∈ (parts g).test ↔ a < n ∧ d a = g) ∧
      (a ∈ (parts g).train ↔ a < n ∧ d a ≠ g) := by simp [parts, stratified]
  have pair (g : Nat) (hg : g < k) : Complement n (parts g) := by
    obtain ⟨a, ha, same⟩ := full g hg
    obtain ⟨b, hb, other⟩ := full (if g = 0 then 1 else 0) (by split <;> omega)
    refine ⟨List.ne_nil_of_mem ((both g b).2.mpr ⟨hb, by split at other <;> omega⟩),
      List.ne_nil_of_mem ((both g a).1.mpr ⟨ha, same⟩), ?_⟩
    simp only [parts, stratified, List.partition_eq_filter_filter]
    exact List.filter_append_perm _ _
  have unique : (tests parts k).Nodup := by
    refine List.pairwise_flatMap.mpr ⟨?_, List.pairwise_lt_range.imp ?_⟩
    · intro g hg
      exact (List.nodup_append.mp ((pair g (List.mem_range.mp hg)).2.2.symm.nodup List.nodup_range)).2.1
    · intro a b lt x hx y hy eq
      have := ((both a x).1.mp hx).2
      have := ((both b y).1.mp hy).2
      grind
  have cover : (tests parts k).Perm (List.range n) := by
    apply (List.perm_ext_iff_of_nodup unique List.nodup_range).mpr
    intro a
    refine ⟨fun h => in_rows pair h, fun h => ?_⟩
    have ha := List.mem_range.mp h
    exact List.mem_flatMap.mpr ⟨d a, List.mem_range.mpr (valid a ha), (both _ _).1.mpr ⟨ha, rfl⟩⟩
  have ok : Partition n parts k := ⟨by omega, pair, cover⟩
  have done := (assigned n parts k _).mpr ⟨ok, rfl⟩
  refine (assigned ..).mpr ⟨ok, ?_⟩
  funext a
  split
  · next ha =>
    exact ((membership done (valid a ha) a).1.mp ((both _ _).1.mpr ⟨ha, rfl⟩)).2.symm
  · next ha =>
    exact ((sentinel ⟨pair, unique⟩ a).mpr (fun h => ha (List.mem_range.mp (cover.subset h)))).symm

theorem representable (n k : Nat) (d : Nat → Nat) :
    (2 ≤ k ∧ ∀ g, g ∈ (List.range n).map d ↔ g < k) ↔
    ∃ p v, assign n p k = some v ∧ (List.range n).map v = (List.range n).map d := by
  constructor
  · rintro ⟨hk, exactIDs⟩
    have valid (a : Nat) (ha : a < n) :=
      (exactIDs (d a)).mp (List.mem_map_of_mem (List.mem_range.mpr ha))
    have full (g : Nat) (hg : g < k) : ∃ a < n, d a = g := by
      simpa using (exactIDs g).mpr hg
    exact ⟨_, _, reconstruct hk valid full, List.map_congr_left fun a ha =>
      ite_eq_left (List.mem_range.mp ha)⟩
  · rintro ⟨p, v, done, same⟩
    obtain ⟨_, hk, _, _, exactIDs⟩ := native_ids done
    rw [← same]
    exact ⟨hk, exactIDs⟩

-- The two sides can each have their own iteration order. Unlike a
-- general solver gather, this reader preserves only fold membership.
theorem reorder (n : Nat) (p q : Nat → Fold) (k : Nat)
    (same : ∀ f < k, (p f).train.Perm (q f).train ∧ (p f).test.Perm (q f).test) :
    assign n p k = assign n q k := by
  suffices scan n p k = scan n q k by rw [assign, assign, this]
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨before, train, test⟩ := Nat.forall_lt_succ_right.mp same
    rw [scan, scan, ih before]
    apply congrArg (Option.bind _)
    funext a
    have both := train.append test
    have valid : complete n (p k) = complete n (q k) := by
      rw [Bool.eq_iff_iff, pair_iff, pair_iff]
      exact ⟨both.symm.trans, both.trans⟩
    have fresh : (p k).test.all (fun i => a i == n) = (q k).test.all (fun i => a i == n) := by
      rw [Bool.eq_iff_iff]
      simp only [List.all_eq_true, test.mem_iff]
    have nonempty {xs ys : List Nat} (h : xs.Perm ys) : xs.isEmpty = ys.isEmpty := by
      rw [Bool.eq_iff_iff]
      simp only [List.isEmpty_iff, List.eq_nil_iff_forall_not_mem, h.mem_iff]
    have writes : (fun i => if i ∈ (p k).test then k else a i) =
        fun i => if i ∈ (q k).test then k else a i := by
      funext i
      by_cases hit : i ∈ (p k).test
      · rw [ite_eq_left hit, ite_eq_left (test.mem_iff.mp hit)]
      · rw [ite_eq_right hit, ite_eq_right (mt test.mem_iff.mpr hit)]
    have sameCheck : check n (p k) a = check n (q k) a := by
      rw [check, check, nonempty train, nonempty test, valid, fresh]
    by_cases accept : check n (q k) a <;> simp [sameCheck, accept, writes]

section External

open SplitSnapshots

def atFold (fs : List Fold) (g : Nat) := fs[g]?.getD ⟨[], []⟩

-- Use the two independent yields of a mutable pair, including the
-- mask-to-positions conversion. On success only its ID survives.
theorem yielded_membership {S : Type} {ps : List (Pair S)} {s : S} {r : Pair S}
    {finish : S → S} {fs : List Fold}
    (hit : ps[f]? = some r)
    (sides : prepare (checked n) (snapshot (fun _ => false) finish ps s).1 = some fs)
    (done : assign n (atFold fs) fs.length = some d) (i : Nat) :
    let q := decode (yielded ((ps.take f).foldl after s) r)
    (i ∈ q.test ↔ i < n ∧ d i = f) ∧ (i ∈ q.train ↔ i < n ∧ d i ≠ f) := by
  obtain ⟨size, pair⟩ := owned_fold (by simp [Stable]) hit sides
  have hf : f < fs.length := size ▸ (List.getElem?_eq_some_iff.mp hit).choose
  simpa only [atFold, pair, Option.getD_some] using membership done hf i

end External

end TargetSplits
