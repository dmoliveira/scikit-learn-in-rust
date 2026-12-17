import CrossFit

namespace ClassColumns

open CrossFit

-- A shared counting argument: n writes covering n distinct keys have
-- no repeats. The writes themselves need not be sorted.
private theorem fill (keys ids : List Nat) (distinct : keys.Nodup)
    (covers : keys ⊆ ids) (size : keys.length = ids.length) : keys.Perm ids := by
  induction keys generalizing ids with
  | nil =>
    have empty : ids = [] := List.length_eq_zero_iff.mp size.symm
    rw [empty]
  | cons a keys ih =>
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp distinct
    have hit := covers List.mem_cons_self
    have tail : keys ⊆ ids.erase a := by
      intro b hb
      have ne : b ≠ a := fun eq => fresh (eq ▸ hb)
      exact (List.mem_erase_of_ne ne).mpr (covers (List.mem_cons_of_mem _ hb))
    have shorter : keys.length = (ids.erase a).length := by
      rw [List.length_erase_of_mem hit, ← size, List.length_cons, Nat.add_sub_cancel]
    exact (List.Perm.cons a (ih _ rest tail shorter)).trans (List.perm_cons_erase hit).symm

theorem coverage_iff (ids : List Nat) (n : Nat) :
    (ids.length = n ∧ ∀ i < n, i ∈ ids) ↔ ids.Perm (List.range n) := by
  constructor
  · rintro ⟨size, covers⟩
    exact (fill _ _ List.nodup_range (fun _ h => covers _ (List.mem_range.mp h))
      (by rw [List.length_range, size])).symm
  · exact fun perm => ⟨by simpa using perm.length_eq,
      fun _ hi => perm.mem_iff.mpr (List.mem_range.mpr hi)⟩

-- The owner buffer is initially empty. Fold f writes its own ID to
-- every validation row before reading its training rows. Repeated writes
-- to the same destination in one fold store the very same ID.
def owner (plan : Nat → Fold) : Nat → Nat → Option Nat
  | 0, _ => none
  | k+1, i => if i ∈ (plan k).test then some k else owner plan k i

def tests (plan : Nat → Fold) (k : Nat) :=
  (List.range k).flatMap fun g => (plan g).test

theorem owner_before {plan : Nat → Fold} {k i f : Nat} (hit : owner plan k i = some f) :
    f < k := by
  induction k with
  | zero => simp [owner] at hit
  | succ k ih =>
    rw [owner] at hit
    split at hit
    · have := Option.some.inj hit
      omega
    · exact Nat.lt_succ_of_lt (ih hit)

theorem fold_stamp (plan : Nat → Fold) (k i : Nat) :
    (owner plan k i = none ↔ i ∉ tests plan k) ∧
    (owner plan (k+1) i = some k ↔ i ∈ (plan k).test) := by
  constructor
  · induction k with
    | zero => simp [owner, tests]
    | succ k ih =>
      rw [owner, show tests plan (k+1) = tests plan k ++ (plan k).test by
        simp [tests, List.range_succ]]
      split <;> simp_all
  · rw [owner]
    split
    · simp_all
    · have ne : owner plan k i ≠ some k := fun h => Nat.lt_irrefl _ (owner_before h)
      simp_all

-- Row vectors and masks have already been checked and decoded. The
-- stack counts writes, checks all slots were touched, and rejects a
-- same-fold training/validation overlap. Training may omit other rows.
def Accepted (plan : Nat → Fold) (k n : Nat) : Prop :=
  (tests plan k).length = n ∧ (∀ i < n, owner plan k i ≠ none) ∧
    ∀ f < k, ∀ i ∈ (plan f).train, owner plan (f+1) i ≠ some f

theorem stack_partition (plan : Nat → Fold) (k n : Nat) :
    Accepted plan k n ↔ (tests plan k).Perm (List.range n) ∧
      ∀ f < k, ∀ i ∈ (plan f).train, i ∉ (plan f).test := by
  have touched (i : Nat) : owner plan k i ≠ none ↔ i ∈ tests plan k := by
    rw [ne_eq, (fold_stamp plan k i).1]
    simp
  have clear (f i : Nat) : owner plan (f+1) i ≠ some f ↔ i ∉ (plan f).test :=
    not_congr (fold_stamp plan f i).2
  simp only [Accepted, touched, clear, ← coverage_iff, and_assoc]

theorem stack_holdout {plan : Nat → Fold} {k n i : Nat}
    (accepted : Accepted plan k n) (inside : i < n) : ∃ f, HeldOut plan k i f := by
  obtain ⟨perm, separate⟩ := (stack_partition _ _ _).mp accepted
  obtain ⟨f, hf, test⟩ := List.mem_flatMap.mp (perm.mem_iff.mpr (List.mem_range.mpr inside))
  have bound := List.mem_range.mp hf
  have unique := perm.symm.nodup List.nodup_range
  obtain ⟨each, across⟩ := List.pairwise_flatMap.mp unique
  have apart (a b : Nat) (lt : a < b) (hb : b < k)
      (ha : i ∈ (plan a).test) (other : i ∈ (plan b).test) : False := by
    have h := List.pairwise_iff_getElem.mp across a b (by simp; omega) (by simp; omega) lt
    simp only [List.getElem_range] at h
    exact h i ha i other rfl
  refine ⟨f, bound, fun h => separate f bound i h test, each f hf, ?_⟩
  intro g hg
  constructor
  · intro hit
    rcases Nat.lt_trichotomy g f with before | eq | after
    · exact (apart g f before bound hit test).elim
    · exact eq
    · exact (apart f g after hg test hit).elim
  · rintro rfl
    exact test

-- Class keys are ranks in a common exact order, including any unknown
-- labels returned by a classifier. Model the left insertion point.
def slot (keys : List Nat) (x : Nat) :=
  (keys.takeWhile fun y => decide (y < x)).length

variable {keys labels : List Nat}

theorem ordered_slot (ordered : keys.Pairwise (· < ·)) {i x : Nat} (atKey : keys[i]? = some x) :
    slot keys x = i := by
  induction keys generalizing i with
  | nil => simp at atKey
  | cons a rest ih =>
    obtain ⟨before, tail⟩ := List.pairwise_cons.mp ordered
    cases i with
    | zero =>
      have eq := Option.some.inj atKey
      simp [slot, eq]
    | succ i =>
      rw [List.getElem?_cons_succ] at atKey
      have lt := before x (List.mem_of_getElem? atKey)
      rw [slot, List.takeWhile_cons, ite_eq_left (decide_eq_true lt), List.length_cons]
      exact congrArg Nat.succ (ih tail atKey)

-- Bounds alone do not rule out an insertion point in a gap.
theorem checked_slot (ordered : keys.Pairwise (· < ·)) (x : Nat) :
    keys[slot keys x]? = some x ↔ x ∈ keys := by
  refine ⟨List.mem_of_getElem?, ?_⟩
  intro known
  obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp known
  rw [ordered_slot ordered hit, hit]

def Valid (keys labels : List Nat) : Prop :=
  (∀ x ∈ labels, keys[slot keys x]? = some x) ∧ (labels.map (slot keys)).Nodup

theorem subset_columns (ordered : keys.Pairwise (· < ·)) :
    Valid keys labels ↔ labels ⊆ keys ∧ labels.Nodup := by
  simp only [Valid, checked_slot ordered, List.nodup_iff_pairwise_ne, List.pairwise_map]
  constructor
  · rintro ⟨known, distinct⟩
    exact ⟨fun _ h => known _ h, distinct.imp (fun ne eq => ne (congrArg _ eq))⟩
  · rintro ⟨known, distinct⟩
    refine ⟨fun _ h => known h, distinct.imp_of_mem ?_⟩
    intro a b ha hb ne same
    have first := (checked_slot ordered a).mpr (known ha)
    rw [same, (checked_slot ordered b).mpr (known hb)] at first
    exact ne (Option.some.inj first.symm)

theorem complete_columns (ordered : keys.Pairwise (· < ·)) :
    (Valid keys labels ∧ labels.length = keys.length) ↔ labels.Perm keys := by
  rw [subset_columns ordered]
  have distinct : keys.Nodup := ordered.imp Nat.ne_of_lt
  exact ⟨fun h => fill _ _ h.1.2 h.1.1 h.2,
    fun p => ⟨⟨p.subset, p.symm.nodup distinct⟩, p.length_eq⟩⟩

-- A full fitted vocabulary needs no padding. A shorter one must match
-- the distinct training labels exactly, irrespective of their order.
theorem fold_columns (ordered : keys.Pairwise (· < ·)) (valid : Valid keys labels)
    (observed : List Nat) (sorted : observed.Pairwise (· < ·))
    (checked : labels.length < keys.length →
      Valid observed labels ∧ labels.length = observed.length) (x : Nat) (known : x ∈ keys) :
    x ∉ labels ↔ labels.length < keys.length ∧ x ∉ observed := by
  by_cases missing : labels.length < keys.length
  · have perm := (complete_columns sorted).mp (checked missing)
    simp only [missing, true_and, perm.mem_iff]
  · obtain ⟨subset, distinct⟩ := (subset_columns ordered).mp valid
    have le := distinct.length_le_of_subset subset
    have perm := (complete_columns ordered).mp ⟨valid, by omega⟩
    simp [missing, perm.mem_iff.mpr known]

-- With all classes present, every slot of an uninitialized output
-- receives a value. With a subset the other slots must start at zero.
theorem complete_writes (ordered : keys.Pairwise (· < ·)) (perm : labels.Perm keys) :
    (labels.map (slot keys)).Perm (List.range keys.length) := by
  have identity : keys.map (slot keys) = List.range keys.length := by
    apply List.ext_getElem
    · simp
    · intro i hi _
      rw [List.getElem_map, List.getElem_range]
      exact ordered_slot ordered (List.getElem?_eq_getElem (by simpa using hi))
  rw [← identity]
  exact perm.map _

-- With arbitrary disjoint splits (including gaps), a count check over
-- the training codes tests coverage of every global label. There is no
-- condition on which classes appear among the validation targets.
theorem training_vocabulary (ordered : keys.Pairwise (· < ·)) (train : List Nat)
    (known : train ⊆ keys) :
    (∀ i < keys.length, 0 < (train.map (slot keys)).count i) ↔ keys ⊆ train := by
  constructor
  · intro counts x hx
    obtain ⟨i, hit⟩ := List.mem_iff_getElem?.mp hx
    obtain ⟨y, hy, eq⟩ := List.mem_map.mp
      (List.count_pos_iff.mp (counts i (List.getElem?_eq_some_iff.mp hit).choose))
    have read := (checked_slot ordered y).mpr (known hy)
    rw [eq, hit] at read
    exact Option.some.inj read.symm ▸ hy
  · intro covers i hi
    exact List.count_pos_iff.mpr (List.mem_map.mpr
      ⟨keys[i], covers (List.getElem_mem hi), ordered_slot ordered (List.getElem?_eq_getElem hi)⟩)

-- On complementary splits this excludes precisely the holdouts taking
-- a whole class, regardless of the order within each side.
theorem training_classes (train test all : List Nat) (k : Nat)
    (split : (train ++ test).Perm all) :
    (∀ i < k, 0 < train.count i) ↔ ∀ i < k, test.count i < all.count i := by
  have count (i : Nat) := split.count_eq i
  simp only [List.count_append] at count
  exact ⟨fun h i hi => by rw [← count]; exact Nat.lt_add_of_pos_left (h i hi),
    fun h i hi => by have := h i hi; rw [← count] at this; omega⟩

-- A single binary response is for the second fitted label. On reversal
-- use the probability complement (total = the scale of one) or negate a
-- margin (total = 0). Inputs represent the values before rounding.
theorem binary_response (lo hi : Nat) (lt : lo < hi) (total positive : Int)
    (perm : labels.Perm [lo, hi]) :
    let reported := if labels[1]? = some hi then positive else total - positive
    (if labels = [lo, hi] then reported else total - reported) = positive := by
  have distinct : labels.Nodup := perm.symm.nodup (by simp [Nat.ne_of_lt lt])
  have len : labels.length = 2 := perm.length_eq
  match labels with
  | a :: b :: rest =>
    have nil : rest = [] := by simp at len; exact len
    subst rest
    have ha := perm.subset (List.mem_cons_self (a := a))
    have hb := perm.subset (List.mem_cons_of_mem a (List.mem_cons_self (a := b)))
    simp at ha hb distinct
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;>
      simp_all <;> omega
  | [] | [_] => simp at len

variable {α : Type}

-- Start with any array (zero for a partial vocabulary), then place
-- local columns from left to right. The specification instead looks
-- up the label at a requested global column in the original pairs.
def spread (keys : List Nat) (row : List (Nat × α)) (init : Nat → α) :=
  row.foldl (fun current pair i =>
    if i = slot keys pair.1 then pair.2 else current i) init

private theorem no_label {row : List (Nat × α)} {x : Nat} (absent : x ∉ row.map Prod.fst) :
    row.lookup x = none := by
  apply List.lookup_eq_none_iff.mpr
  intro pair hp
  exact bne_iff_ne.mpr (fun eq => absent (List.mem_map.mpr ⟨pair, hp, eq.symm⟩))

private theorem has_label {row : List (Nat × α)} {x : Nat} {v : α}
    (unique : (row.map Prod.fst).Nodup) (hit : (x, v) ∈ row) :
    row.lookup x = some v := by
  obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp hit
  rw [List.map_append, List.map_cons] at unique
  have disjoint := (List.nodup_append.mp unique).2.2
  exact List.lookup_eq_some_iff.mpr ⟨before, after, rfl,
    fun p hp => bne_iff_ne.mpr (Ne.symm (disjoint _ (List.mem_map_of_mem hp) _ List.mem_cons_self))⟩

private theorem read_spread (ordered : keys.Pairwise (· < ·)) (row : List (Nat × α))
    (known : row.map Prod.fst ⊆ keys) (distinct : (row.map Prod.fst).Nodup)
    {i x : Nat} (atKey : keys[i]? = some x) (init : Nat → α) :
    spread keys row init i = (row.lookup x).getD (init i) := by
  induction row generalizing init with
  | nil => rfl
  | cons pair tail ih =>
    obtain ⟨y, value⟩ := pair
    rw [List.map_cons] at known distinct
    obtain ⟨fresh, unique⟩ := List.nodup_cons.mp distinct
    have rest : tail.map Prod.fst ⊆ keys :=
      fun _ h => known (List.mem_cons_of_mem _ h)
    have step : spread keys ((y, value) :: tail) init =
        spread keys tail (fun j => if j = slot keys y then value else init j) := rfl
    rw [step, ih rest unique, List.lookup_cons]
    by_cases eq : x = y
    · subst y
      simp [no_label fresh, ordered_slot ordered atKey]
    · have ne : i ≠ slot keys y := by
        intro e
        have hit := (checked_slot ordered y).mpr (known List.mem_cons_self)
        rw [← e, atKey] at hit
        exact eq (Option.some.inj hit)
      simp [ne, beq_eq_false_iff_ne.mpr eq]

def aligned (keys labels : List Nat) (values : List α) (zero : α) :=
  spread keys (labels.zip values) (fun _ => zero)

theorem aligned_column (ordered : keys.Pairwise (· < ·)) (valid : Valid keys labels)
    (values : List α) (width : labels.length = values.length) (zero : α)
    {i x : Nat} (atKey : keys[i]? = some x) :
    aligned keys labels values zero i = ((labels.zip values).lookup x).getD zero := by
  obtain ⟨known, unique⟩ := (subset_columns ordered).mp valid
  apply read_spread ordered _ _ _ atKey
  · rwa [List.map_fst_zip (Nat.le_of_eq width)]
  · rwa [List.map_fst_zip (Nat.le_of_eq width)]

theorem padded_column (ordered : keys.Pairwise (· < ·)) (valid : Valid keys labels)
    (values : List α) (width : labels.length = values.length) (zero : α)
    {i x : Nat} (atKey : keys[i]? = some x) (absent : x ∉ labels) :
    aligned keys labels values zero i = zero := by
  have miss : x ∉ (labels.zip values).map Prod.fst := by
    rwa [List.map_fst_zip (Nat.le_of_eq width)]
  rw [aligned_column ordered valid values width zero atKey, no_label miss]
  rfl

theorem reported_column (ordered : keys.Pairwise (· < ·)) (valid : Valid keys labels)
    (values : List α) (width : labels.length = values.length) (init : Nat → α)
    (j : Nat) (hj : j < labels.length) :
    let i := slot keys labels[j]
    i < keys.length ∧ spread keys (labels.zip values) init i = values[j]'(by omega) := by
  intro i
  have hit : keys[i]? = some labels[j] := valid.1 _ (List.getElem_mem _)
  have width' := List.map_fst_zip (Nat.le_of_eq width)
  obtain ⟨known, unique⟩ := (subset_columns ordered).mp valid
  rw [← width'] at known unique
  have pair : (labels[j], values[j]'(by omega)) ∈ labels.zip values :=
    List.mem_iff_getElem.mpr ⟨j, by simp; omega, List.getElem_zip⟩
  refine ⟨(List.getElem?_eq_some_iff.mp hit).choose, ?_⟩
  rw [read_spread ordered _ known unique hit, has_label unique pair]
  rfl

-- The fast path returns the original array without a copy.
theorem identity_columns (ordered : keys.Pairwise (· < ·)) (values : List α)
    (width : keys.length = values.length) (zero : α) :
    (List.range keys.length).map (aligned keys keys values zero) = values := by
  have valid := ((complete_columns ordered).mpr (List.Perm.refl keys)).1
  apply List.ext_getElem
  · simp [width]
  · intro i hi _
    have room : i < keys.length := by simpa using hi
    rw [List.getElem_map, List.getElem_range, aligned]
    have saved := (reported_column ordered valid values width (fun _ => zero) i room).2
    rw [ordered_slot ordered (List.getElem?_eq_getElem room)] at saved
    exact saved

-- A permutation has to move labels and values together, even on a fold
-- missing some classes. The output is compared at the same global ID.
theorem reordered_columns (ordered : keys.Pairwise (· < ·)) {a b : List (Nat × α)}
    (valid : Valid keys (a.map Prod.fst)) (perm : a.Perm b) (init : Nat → α)
    (i : Nat) (hi : i < keys.length) :
    spread keys a init i = spread keys b init i := by
  obtain ⟨known, unique⟩ := (subset_columns ordered).mp valid
  have names := perm.map Prod.fst
  have subset : b.map Prod.fst ⊆ keys := fun _ h => known (names.mem_iff.mpr h)
  have hit := List.getElem?_eq_getElem hi
  rw [read_spread ordered _ known unique hit, read_spread ordered _ subset (names.nodup unique) hit]
  by_cases present : keys[i] ∈ a.map Prod.fst
  · obtain ⟨⟨x, v⟩, hx, eq⟩ := List.mem_map.mp present
    change x = keys[i] at eq
    subst x
    rw [has_label unique hx, has_label (names.nodup unique) (perm.mem_iff.mp hx)]
  · rw [no_label present, no_label (mt names.mem_iff.mpr present)]

private theorem lookup_mass (vocab : List Nat) (row : List (Nat × Nat))
    (distinct : vocab.Nodup) (known : row.map Prod.fst ⊆ vocab)
    (unique : (row.map Prod.fst).Nodup) :
    (vocab.map fun x => (row.lookup x).getD 0).sum = (row.map Prod.snd).sum := by
  induction row generalizing vocab with
  | nil => simp [List.map_const', List.sum_replicate_nat]
  | cons pair tail ih =>
    obtain ⟨x, v⟩ := pair
    rw [List.map_cons] at known unique
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp unique
    have hit : x ∈ vocab := known List.mem_cons_self
    have remains : tail.map Prod.fst ⊆ vocab.erase x := by
      intro y hy
      have ne : y ≠ x := fun eq => fresh (eq ▸ hy)
      exact (List.mem_erase_of_ne ne).mpr (known (List.mem_cons_of_mem _ hy))
    rw [((List.perm_cons_erase hit).map _).sum_nat, List.map_cons, List.sum_cons,
      List.map_cons, List.sum_cons]
    congr 1
    · simp
    · rw [← ih _ (distinct.erase _) remains rest]
      congr 1
      apply List.map_congr_left
      intro y hy
      have ne : y ≠ x := fun eq => distinct.not_mem_erase (eq ▸ hy)
      simp [List.lookup_cons, beq_eq_false_iff_ne.mpr ne]

-- Integer units of probability: zero padding and reordering conserve
-- the mass even if a strictly smaller vocabulary was used for fitting.
theorem aligned_mass (ordered : keys.Pairwise (· < ·)) (valid : Valid keys labels)
    (values : List Nat) (width : labels.length = values.length) :
    ((List.range keys.length).map (aligned keys labels values 0)).sum = values.sum := by
  have columns : (List.range keys.length).map (aligned keys labels values 0) =
      keys.map (fun x => ((labels.zip values).lookup x).getD 0) := by
    apply List.ext_getElem
    · simp
    · intro i hi _
      rw [List.getElem_map, List.getElem_range, List.getElem_map]
      exact aligned_column ordered valid values width 0 (List.getElem?_eq_getElem (by simpa using hi))
  obtain ⟨known, unique⟩ := (subset_columns ordered).mp valid
  rw [← List.map_fst_zip (Nat.le_of_eq width)] at known unique
  rw [columns, lookup_mass _ _ (ordered.imp Nat.ne_of_lt) known unique,
    List.map_snd_zip (Nat.le_of_eq width.symm)]

-- A binary link with just one fitted label has no second destination.
-- The only distribution on that singleton places the entire unit there.
theorem singleton_link (ordered : keys.Pairwise (· < ·)) {x : Nat} (known : x ∈ keys)
    (a b unit : Nat) (normalized : a + b = unit) (i : Nat) (hi : i < keys.length) :
    aligned keys [x] [unit] 0 i = if keys[i] = x then a + b else 0 := by
  have valid : Valid keys [x] := (subset_columns ordered).mpr (by simp [known])
  rw [aligned_column ordered valid [unit] rfl 0 (List.getElem?_eq_getElem hi), normalized]
  by_cases h : keys[i] = x
  · simp [h]
  · simp [List.lookup_cons, h, beq_eq_false_iff_ne.mpr h]

-- Compose the accepted explicit split plan, column scatter and held-out
-- write. Every cell of a common-width probability stack receives exactly
-- one value, indexed by the global label and the original query row.
def blocks (keys : List Nat) (names : Nat → Nat → List Nat)
    (values : Nat → Nat → List (List α)) (zero : α) (j f : Nat) :=
  (values j f).map fun row => aligned keys (names j f) row zero

theorem stacked_column {plan : Nat → Fold} {k n row j members i x : Nat}
    (accepted : Accepted plan k n) (inside : row < n) (member : j < members)
    (ordered : keys.Pairwise (· < ·)) (atKey : keys[i]? = some x)
    (names : Nat → Nat → List Nat) (values : Nat → Nat → List (List α)) (zero : α)
    (valid : ∀ f < k, Valid keys (names j f))
    (rows : ∀ f < k, (values j f).length = (plan f).test.length)
    (width : ∀ f < k, ∀ v ∈ values j f, (names j f).length = v.length) :
    ∃ (f r : Nat) (v : List α), HeldOut plan k row f ∧ (plan f).test[r]? = some row ∧
      (values j f)[r]? = some v ∧ ∀ byFold,
      writes byFold members k keys.length row (j * keys.length + i) plan
        (blocks keys names values zero) = [(((names j f).zip v).lookup x).getD zero] := by
  obtain ⟨f, held⟩ := stack_holdout accepted inside
  have column := (List.getElem?_eq_some_iff.mp atKey).choose
  obtain ⟨_, r, alignedRow, atRow, atValue, write⟩ := out_of_fold held member column
    (blocks keys names values zero) (by simp [blocks, rows f held.bound])
  rw [blocks, List.getElem?_map] at atValue
  obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp atValue
  refine ⟨f, r, v, held, atRow, hv, ?_⟩
  intro byFold
  rw [write, aligned_column ordered (valid f held.bound) v
    (width f held.bound v (List.mem_of_getElem? hv)) zero atKey]

-- Fix one query. The member axis of a soft vote contains one aligned
-- class row per active member. Flattening concatenates those rows.
def flat (width : Nat) (members : List (Nat → α)) :=
  members.flatMap fun row => (List.range width).map row

theorem flat_member (width : Nat) (members : List (Nat → α)) (j i : Nat)
    (row : Nat → α) (member : members[j]? = some row) (column : i < width) :
    (flat width members).length = members.length * width ∧
      (flat width members)[j * width + i]? = some (row i) := by
  constructor
  · simp [flat, List.length_flatMap, List.map_const', List.sum_replicate_nat]
  · induction members generalizing j with
    | nil => simp at member
    | cons head tail ih =>
      rw [flat, List.flatMap_cons]
      cases j with
      | zero =>
        have eq : head = row := Option.some.inj member
        rw [Nat.zero_mul, Nat.zero_add, List.getElem?_append_left (by simpa),
          List.getElem?_map, List.getElem?_range column, eq]
        rfl
      | succ j =>
        rw [Nat.succ_mul, List.getElem?_append_right (by simp; omega),
          List.length_map, List.length_range, show j*width + width + i - width = j*width + i by omega]
        exact ih j member

-- Python voters are trained on integer codes. The local label itself
-- is therefore the global destination, even if it is not the local ID.
theorem soft_layout (width : Nat) (members : List (Nat → α)) (j : Nat)
    (perm : labels.Perm (List.range width)) (values : List α)
    (shape : labels.length = values.length) (zero : α)
    (member : members[j]? = some (aligned (List.range width) labels values zero))
    (c : Nat) (column : c < labels.length) :
    let code := labels[c]
    let value := values[c]'(by omega)
    code < width ∧ (members[j]?.map (fun row => row code)) = some value ∧
      (flat width members)[j * width + code]? = some value := by
  intro code value
  have valid := ((complete_columns List.pairwise_lt_range).mpr perm).1
  have bound : code < width := List.mem_range.mp (perm.subset (List.getElem_mem column))
  have saved := (reported_column List.pairwise_lt_range valid values shape
    (fun _ => zero) c column).2
  rw [ordered_slot List.pairwise_lt_range (List.getElem?_range bound)] at saved
  change aligned (List.range width) labels values zero code = value at saved
  exact ⟨bound, by rw [member, Option.map_some, saved],
    ((flat_member width members j code _ member bound).2.trans (congrArg some saved))⟩

end ClassColumns
