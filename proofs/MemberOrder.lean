import Voting

namespace MemberOrder

-- Validated Python names are distinct keys; they need not sort in
-- declaration order. A none slot is the literal "drop" marker.
-- The fit itself (including each member's fold loop) is opaque.
variable {A B E F : Type}
abbrev Slots (A : Type) := List (Option A × Nat)
def tasks (slots : Slots A) := Voting.active slots
def names (slots : Slots A) := Voting.weights slots
def models (slots : Slots A) := Voting.predictions slots

theorem task_keys (slots : Slots A) :
    (tasks slots).map Prod.snd = names slots ∧
    (tasks slots).map Prod.fst = models slots ∧
    (tasks slots).length = (models slots).length := by
  obtain ⟨same, pairs⟩ := Voting.weight_pairs slots
  rw [tasks, ← pairs, List.map_snd_zip (Nat.le_of_eq same.symm),
    List.map_fst_zip (Nat.le_of_eq same), List.length_zip, same, Nat.min_self]
  exact ⟨rfl, rfl, same.symm⟩

theorem task_index (before after : Slots A) (key : Nat) (a : A) :
    let i := (tasks before).length
    (tasks (before ++ (some a, key) :: after))[i]? = some (a, key) ∧
    tasks (before ++ (none, key) :: after) = tasks (before ++ after) := by
  simp [tasks, Voting.active]

-- Evaluate n_jobs as an integer before adding the CPU count. A missing
-- or zero CPU count means one. The limit concerns simultaneous workers,
-- not futures already submitted or the threads inside a native call.
def workers (n cpus : Nat) (jobs : Option Int) : Option Nat :=
  let j := jobs.getD 1
  if j = 0 then none else
    some (min n (if j < 0 then max 1 ((max cpus 1 : Nat) + 1 + j).toNat else j.toNat))

theorem worker_limit (n cpus : Nat) (jobs : Option Int) (active : 0 < n) :
    (workers n cpus jobs = none ↔ jobs = some 0) ∧
    ∀ w, workers n cpus jobs = some w → 1 ≤ w ∧ w ≤ n := by
  cases jobs with
  | none => simp [workers]; omega
  | some j =>
    simp only [workers, Option.getD_some, Option.some.injEq]
    split
    · simp_all
    · simp; split <;> omega

theorem cpu_relative (n cpus spare : Nat) :
    workers n cpus (some (-(spare : Int) - 1)) =
      some (min n (max 1 (cpus - spare))) := by
  simp only [workers, Option.getD_some, ite_eq_right (by omega : -(spare : Int) - 1 ≠ 0),
    ite_eq_left (by omega : -(spare : Int) - 1 < 0), Option.some.injEq]
  omega

-- A completion carries its submission index. Model each future as a
-- slot, not as the next item to arrive. Some jobs may still be absent
-- after an earlier error. They must never look like a shorter success.
abbrev Log (E A : Type) := List (Except E A × Nat)
def read (done : Log E A) (i : Nat) := (done.map Prod.swap).lookup i

theorem completed_slot {done : Log E A} (unique : (done.map Prod.snd).Nodup)
    (i : Nat) (value : Except E A) :
    read done i = some value ↔ (value, i) ∈ done := by
  constructor
  · intro h
    obtain ⟨before, after, eq, _⟩ := List.lookup_eq_some_iff.mp h
    have hit : (i, value) ∈ done.map Prod.swap := by rw [eq]; simp
    obtain ⟨⟨v,j⟩, here, same⟩ := List.mem_map.mp hit
    simp [Prod.swap] at same
    obtain ⟨rfl, rfl⟩ := same
    exact here
  · intro hit
    obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp hit
    rw [List.map_append, List.map_cons] at unique
    have disjoint := (List.nodup_append.mp unique).2.2
    refine List.lookup_eq_some_iff.mpr ⟨before.map Prod.swap, after.map Prod.swap,
      by simp, ?_⟩
    intro p hp
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hp
    exact bne_iff_ne.mpr (Ne.symm (disjoint _ (List.mem_map_of_mem hv) _ List.mem_cons_self))

def serial : List (Except E A) → Except E (List A)
  | [] => .ok []
  | .error e :: _ => .error e
  | .ok a :: more => (serial more).map (a :: ·)

def gather (done : Log E A) (start : Nat) : Nat → Option (Except E (List A))
  | 0 => some (.ok [])
  | n + 1 =>
    match read done start with
    | none => none
    | some (.error e) => some (.error e)
    | some (.ok a) => (gather done (start+1) n).map (Except.map (a :: ·))

private theorem ready (done : Log E A) (unique : (done.map Prod.snd).Nodup)
    (results : List (Except E A)) (start : Nat)
    (seen : results.zipIdx start ⊆ done) :
    gather done start results.length = some (serial results) := by
  induction results generalizing start with
  | nil => rfl
  | cons v more ih =>
    rw [List.zipIdx_cons] at seen
    have hit := (completed_slot unique start v).mpr (seen List.mem_cons_self)
    have rest := ih (start+1) fun _ h => seen (List.mem_cons_of_mem _ h)
    cases v <;> simp [gather, hit, serial, rest]

-- Any completion order works for fixed per-task outcomes, including
-- repeated equal results and multiple failures with different errors.
theorem ordered_results (results : List (Except E A)) (done : Log E A)
    (all : results.zipIdx.Perm done) :
    gather done 0 results.length = some (serial results) := by
  apply ready done _ _ _ all.subset
  apply (all.map Prod.snd).nodup
  rw [List.zipIdx_map_snd]
  exact List.nodup_range'

theorem all_success (values : List A) :
    serial (values.map (Except.ok (ε := E))) = .ok values := by
  induction values with
  | nil => rfl
  | cons a tail ih => rw [List.map_cons, serial, ih]; rfl

-- It suffices to have a successful prefix and the subsequent failure.
-- Cancellation, further errors or side effects past it cannot choose
-- which error to report. The prefix need not arrive in order.
theorem first_error (before : List A) (e : E) (done : Log E A)
    (unique : (done.map Prod.snd).Nodup) (start later : Nat)
    (seen : ((before.map Except.ok) ++ [Except.error e]).zipIdx start ⊆ done) :
    gather done start (before.length + 1 + later) = some (.error e) := by
  induction before generalizing start with
  | nil =>
    have h := (completed_slot unique start (.error e)).mpr (seen (by simp [List.zipIdx_cons]))
    rw [List.length_nil, Nat.add_comm _ later, gather, h]
  | cons a more ih =>
    rw [List.map_cons, List.cons_append, List.zipIdx_cons] at seen
    have h := (completed_slot unique start (.ok a)).mpr (seen List.mem_cons_self)
    have rest := ih (start+1) fun _ v => seen (List.mem_cons_of_mem _ v)
    rw [List.length_cons, show more.length + 1 + 1 + later = more.length + 1 + later + 1
      by omega, gather, h]
    simp [rest, Except.map]

-- Waiting for the next future cannot turn a prefix into a completed
-- list. In particular, StopIteration inside train must be an error.
theorem incomplete_prefix (before : List A) (done : Log E A)
    (unique : (done.map Prod.snd).Nodup) (start later : Nat)
    (seen : (before.map Except.ok).zipIdx start ⊆ done)
    (gap : start + before.length ∉ done.map Prod.snd) :
    gather done start (before.length + 1 + later) = none := by
  induction before generalizing start with
  | nil =>
    have h : read done start = none := by
      apply List.lookup_eq_none_iff.mpr
      intro p hp
      obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hp
      apply bne_iff_ne.mpr
      intro eq
      exact gap (by simpa [eq] using (List.mem_map_of_mem (f := Prod.snd) hv))
    rw [List.length_nil, Nat.add_comm _ later, gather, h]
  | cons a more ih =>
    rw [List.map_cons, List.zipIdx_cons] at seen
    have h := (completed_slot unique start (.ok a)).mpr (seen List.mem_cons_self)
    have rest := ih (start+1) (fun _ v => seen (List.mem_cons_of_mem _ v))
      (by rw [show start+1+more.length = start + (a :: more).length by simp; omega]; exact gap)
    rw [List.length_cons, show more.length + 1 + 1 + later = more.length + 1 + later + 1
      by omega, gather, h]
    simp [rest]

-- Strictly zip models to the snapshot's active slots. A drop consumes
-- no result. Never expose an old template as if it were a fitted model.
def store : Slots A → List B → Option (Slots B)
  | [], [] => some []
  | [], _ :: _ => none
  | (none, key) :: slots, bs => (store slots bs).map ((none, key) :: ·)
  | (some _, _) :: _, [] => none
  | (some _, key) :: slots, b :: bs => (store slots bs).map ((some b, key) :: ·)

def layout (slots : Slots A) := slots.map fun x => (x.1.isSome, x.2)

theorem strict_store (slots : Slots A) (bs : List B) :
    (store slots bs).isSome = true ↔ bs.length = (tasks slots).length := by
  induction slots generalizing bs with
  | nil => cases bs <;> simp [tasks, Voting.active, store]
  | cons p slots ih =>
    obtain ⟨a,key⟩ := p
    cases a <;> cases bs <;> simp [store, ih, tasks, Voting.active]

theorem stored_schema {slots : Slots A} {bs : List B} {out : Slots B}
    (stored : store slots bs = some out) :
    layout out = layout slots ∧ names out = names slots ∧ models out = bs ∧
      tasks out = bs.zip (names slots) := by
  suffices h : layout out = layout slots ∧ names out = names slots ∧ models out = bs by
    refine ⟨h.1, h.2.1, h.2.2, ?_⟩
    rw [← h.2.1, ← h.2.2]
    exact (Voting.weight_pairs out).2.symm
  induction slots generalizing bs out with
  | nil =>
    cases bs with
    | nil => simp [store] at stored; subst out; exact ⟨rfl,rfl,rfl⟩
    | cons => simp [store] at stored
  | cons p slots ih =>
    obtain ⟨a,key⟩ := p
    cases a with
    | none =>
      rw [store, Option.map_eq_some_iff] at stored
      obtain ⟨tail, h, rfl⟩ := stored
      simpa [layout, names, models, Voting.weights, Voting.predictions] using ih h
    | some a =>
      cases bs with
      | nil => simp [store] at stored
      | cons b bs =>
        rw [store, Option.map_eq_some_iff] at stored
        obtain ⟨tail, h, rfl⟩ := stored
        simpa [layout, names, models, Voting.weights, Voting.predictions] using ih h

-- A direct specification: keep all original keys in place, replacing
-- only the active values by their independent full-data fits.
def refit (slots : Slots A) (fit : A × Nat → B) : Slots B :=
  slots.map fun p => (p.1.map (fun a => fit (a, p.2)), p.2)

theorem independent_refits (slots : Slots A) (fit : A × Nat → B) :
    store slots ((tasks slots).map fit) = some (refit slots fit) := by
  induction slots with
  | nil => rfl
  | cons p slots ih =>
    obtain ⟨a,key⟩ := p
    cases a <;> simp [tasks, Voting.active, refit, store] at ih ⊢ <;> rw [ih] <;> rfl

theorem named_model (slots : Slots A) (fit : A × Nat → B)
    (unique : (slots.map Prod.snd).Nodup) (key : Nat) (a : Option A)
    (hit : (a, key) ∈ slots) :
    ((refit slots fit).map Prod.swap).lookup key =
      some (a.map fun x => fit (x, key)) := by
  obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp hit
  rw [List.map_append, List.map_cons] at unique
  have disjoint := (List.nodup_append.mp unique).2.2
  refine List.lookup_eq_some_iff.mpr ⟨(refit before fit).map Prod.swap,
    (refit after fit).map Prod.swap, by simp [refit], ?_⟩
  intro p hp
  obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hp
  obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hv
  exact bne_iff_ne.mpr (Ne.symm (disjoint _ (List.mem_map_of_mem hu) _ List.mem_cons_self))

-- Reusing the successful schema for weights is safe even when the
-- original input list later changes. Weights may change between calls.
def weighted (slots : Slots A) (ws : List F) :=
  (slots.map Prod.fst).zip ws

theorem fitted_weights {slots : Slots A} {bs : List B} {out : Slots B}
    (stored : store slots bs = some out) (ws : List F) (width : ws.length = slots.length) :
    Voting.weights (weighted out ws) = Voting.weights (weighted slots ws) ∧
      Voting.active (weighted out ws) = bs.zip (Voting.weights (weighted slots ws)) := by
  have schema := stored_schema stored
  have size : out.length = slots.length := by
    simpa [layout] using congrArg List.length schema.1
  have aligned {xs : Slots A} {ys : Slots B} (h : layout ys = layout xs) (ws : List F) :
      Voting.weights (weighted ys ws) = Voting.weights (weighted xs ws) := by
    induction xs generalizing ys ws with
    | nil => cases ys <;> simp [layout, weighted, Voting.weights] at h ⊢
    | cons x xs ih =>
      cases ys with
      | nil => simp [layout] at h
      | cons y ys =>
        obtain ⟨a,k⟩ := x
        obtain ⟨b,j⟩ := y
        have tail : layout ys = layout xs := (List.cons.inj h).2
        have head : b.isSome = a.isSome := congrArg Prod.fst (List.cons.inj h).1
        cases ws with
        | nil => simp [weighted, Voting.weights]
        | cons w ws =>
          have rest := ih tail ws
          cases a <;> cases b <;> simp [weighted, Voting.weights] at head rest ⊢ <;> exact rest
  have same := aligned schema.1 ws
  have packed : Voting.predictions (weighted out ws) = bs := by
    rw [weighted, Voting.predictions, ← schema.2.2.1]
    have asMap : ∀ ps : List (Option B × F),
        ps.filterMap Prod.fst = (ps.map Prod.fst).filterMap id := by
      intro ps
      rw [List.filterMap_map]; rfl
    rw [asMap, List.map_fst_zip (by simp [width, size]), List.filterMap_map]
    rfl
  exact ⟨same, by rw [← (Voting.weight_pairs _).2, same, packed]⟩

-- Read feature_names_in_ in fitted order. A missing attribute leaves
-- the current value alone; a new fit always starts from none.
def metadata (field : B → Option F) (bs : List B) :=
  bs.foldl (fun prev b => (field b).or prev) none

theorem last_metadata (field : B → Option F) (bs : List B) :
    metadata field bs = (bs.filterMap field).getLast? := by
  suffices h : ∀ init, bs.foldl (fun prev b => (field b).or prev) init =
      (bs.filterMap field).getLast?.or init by
    simpa [metadata] using h none
  induction bs with
  | nil => intro init; rfl
  | cons b bs ih =>
    intro init
    rw [List.foldl_cons, ih]
    cases hb : field b with
    | none => simp [hb]
    | some value =>
      cases h : (bs.filterMap field).getLast? <;> simp [hb, List.getLast?_cons, h]

-- A stack task returns its full refit, selected response method, and
-- held-out block. Unpack once for final training; at query time pair
-- the separately stored models and methods. The blocks may differ.
theorem stack_methods (results : List (B × F × A)) :
    results.unzip.1.zip results.unzip.2.unzip.1 =
      results.map (fun p => (p.1, p.2.1)) ∧
    results.unzip.2.unzip.2 = results.map (fun p => p.2.2) := by
  simp only [List.unzip_fst, List.unzip_snd, List.map_map]
  exact ⟨(List.zip_of_prod (by rw [List.map_map]; rfl) (by rw [List.map_map]; rfl)).symm, rfl⟩

-- A row's schema consists of the ordered block widths and whether
-- inputs follow them. No common width or nonempty block is needed.
def columns (blocks : List (List A)) (x : List A) (pass : Bool) :=
  blocks.flatten ++ if pass then x else []

theorem stack_column (before after : List (List A)) (block x : List A)
    (pass : Bool) (j : Nat) (inside : j < block.length) :
    (columns (before ++ block :: after) x pass)[(before.map List.length).sum + j]? =
      block[j]? := by
  rw [columns, List.flatten_append, List.flatten_cons, List.append_assoc,
    List.getElem?_append_right (by rw [List.length_flatten]; omega),
    List.length_flatten, Nat.add_sub_cancel_left, List.append_assoc,
    List.getElem?_append_left inside]

theorem input_tail (blocks : List (List A)) (x : List A) (pass : Bool) (j : Nat) :
    (columns blocks x pass)[(blocks.map List.length).sum + j]? =
      if pass then x[j]? else none := by
  rw [columns, List.getElem?_append_right (by rw [List.length_flatten]; omega),
    List.length_flatten, Nat.add_sub_cancel_left]
  cases pass <;> simp

-- Finalization can fail too (e.g. while fitting the stack's final
-- estimator). Return an error without ever committing a partial schema.
abbrev State (B F : Type) := Slots B × F

def finish (slots : Slots A) (finalize : List B → Except E F) :
    Option (Except E (List B)) → Option (Except E (State B F))
  | none => none
  | some (.error e) => some (.error e)
  | some (.ok bs) => (store slots bs).map fun out => (finalize bs).map (out, ·)

def commit (previous : Option (State B F)) :
    Option (Except E (State B F)) → Option (State B F)
  | some (.ok next) => some next
  | _ => previous

theorem published_members (slots : Slots A) (fit : A × Nat → B)
    (done : Log E B) (all : (((tasks slots).map fit).map Except.ok).zipIdx.Perm done)
    (finalize : List B → Except E F) :
    finish slots finalize (gather done 0 (tasks slots).length) =
      some ((finalize ((tasks slots).map fit)).map (refit slots fit, ·)) := by
  have result := ordered_results _ _ all
  rw [List.length_map, List.length_map, all_success] at result
  rw [result, finish, independent_refits]
  rfl

theorem failed_member (slots : Slots A) (finalize : List B → Except E F)
    (previous : Option (State B F)) (done : Log E B) (unique : (done.map Prod.snd).Nodup)
    (before : List B) (e : E) (valid : before.length < (tasks slots).length)
    (seen : ((before.map Except.ok) ++ [Except.error e]).zipIdx ⊆ done) :
    let result := finish slots finalize (gather done 0 (tasks slots).length)
    result = some (.error e) ∧ commit previous result = previous := by
  have err := first_error before e done unique 0 ((tasks slots).length - (before.length + 1)) seen
  rw [Nat.add_sub_of_le valid] at err
  rw [err]
  exact ⟨rfl, rfl⟩

theorem failed_final (slots : Slots A) (fit : A × Nat → B)
    (done : Log E B) (all : (((tasks slots).map fit).map Except.ok).zipIdx.Perm done)
    (finalize : List B → Except E F) (previous : Option (State B F)) (e : E)
    (bad : finalize ((tasks slots).map fit) = .error e) :
    commit previous (finish slots finalize (gather done 0 (tasks slots).length)) = previous := by
  rw [published_members slots fit done all, bad]
  rfl

end MemberOrder
