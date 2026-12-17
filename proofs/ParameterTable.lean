import SearchRanks

namespace ParameterTable

-- Nat keys stand for parameter names with exact identity. A setting can
-- itself be optional, masked or structured: no equality on values is needed.
variable {A B S : Type}
abbrev Row (α : Type) := List (Nat × α)
abbrev Unique {K : Type} (p : List (K × A)) := (p.map Prod.fst).Nodup

def keys (rows : List (Row A)) := (rows.flatMap (·.map Prod.fst)).eraseDups

theorem column_keys (rows : List (Row A)) :
    (keys rows).Nodup ∧ ∀ k, k ∈ keys rows ↔ ∃ p ∈ rows, k ∈ p.map Prod.fst := by
  exact ⟨Stratified.distinct_keys _, fun _ => List.mem_eraseDups.trans List.mem_flatMap⟩

-- Restrict the outer row scan to one bucket: a dictionary contributes
-- exactly its own (row number, setting) pair when it has this key.
def entries (rows : List (Row A)) (k : Nat) : Row A :=
  rows.zipIdx.filterMap fun p => (p.1.lookup k).map (p.2, ·)

theorem column_entry (rows : List (Row A)) (k i : Nat) (v : A) :
    (i, v) ∈ entries rows k ↔ ∃ p, rows[i]? = some p ∧ p.lookup k = some v := by
  simp [entries, List.mem_filterMap, List.mem_zipIdx_iff_getElem?, Option.map_eq_some_iff]

theorem write_order (rows : List (Row A)) (k : Nat) :
    ((entries rows k).map Prod.fst).Sublist (List.range rows.length) := by
  rw [entries, List.range_eq_range', ← List.zipIdx_map_snd]
  generalize rows.zipIdx = pairs
  induction pairs with
  | nil => simp
  | cons p more ih =>
    rw [List.filterMap_cons, List.map_cons]
    cases p.1.lookup k with
    | none => exact ih.cons p.2
    | some => exact ih.cons_cons p.2

theorem write_count (rows : List (Row A)) (k : Nat) :
    (entries rows k).length = rows.countP fun r => (r.lookup k).isSome := by
  have len := List.countP_map (p := fun r : Row A => (r.lookup k).isSome)
    (f := Prod.fst) (l := rows.zipIdx)
  rw [List.zipIdx_map_fst] at len
  simp [entries, List.length_filterMap_eq_countP, len, Function.comp_def]

theorem binding {K : Type} [BEq K] [LawfulBEq K] {p : List (K × A)}
    (ok : Unique p) (k : K) (v : A) :
    p.lookup k = some v ↔ (k, v) ∈ p := by
  constructor
  · intro h
    obtain ⟨before, after, rfl, _⟩ := List.lookup_eq_some_iff.mp h
    simp
  · intro h
    obtain ⟨before, after, rfl⟩ := List.mem_iff_append.mp h
    rw [Unique, List.map_append, List.map_cons] at ok
    have apart := (List.nodup_append.mp ok).2.2
    refine List.lookup_eq_some_iff.mpr ⟨before, after, rfl, ?_⟩
    exact fun _ hp => bne_iff_ne.mpr (Ne.symm (apart _ (List.mem_map_of_mem hp) _ List.mem_cons_self))

private theorem bucket {rows : List (Row A)} {i : Nat} {p : Row A}
    (hit : rows[i]? = some p) (k : Nat) : (entries rows k).lookup i = p.lookup k := by
  have ok : Unique (entries rows k) := List.nodup_range.sublist (write_order rows k)
  have eq (v : A) : (entries rows k).lookup i = some v ↔ p.lookup k = some v := by
    rw [binding ok, column_entry]
    simp [hit]
  cases a : (entries rows k).lookup i with
  | some v => exact ((eq v).mp a).symm
  | none =>
    cases b : p.lookup k with
    | none => rfl
    | some v => exact a.symm.trans ((eq v).mpr b)

-- The payload buffer starts with arbitrary contents. Only a write to
-- that position can clear the outer mask. Encoding may differ by column.
abbrev Cell (β : Type) := β × Bool
abbrev Columns (β : Type) := Nat → Nat → Cell β

def write (pack : A → B) (buffer : Nat → Cell B) (entry : Nat × A) (i : Nat) :=
  if i = entry.1 then (pack entry.2, false) else buffer i

def columns (rows : List (Row A)) (pack : Nat → A → B) (init : Nat → Nat → B) : Columns B :=
  fun k => (entries rows k).foldl (write (pack k)) (fun i => (init k i, true))

private theorem scatter (writes : Row A) (ok : Unique writes) (pack : A → B)
    (init : Nat → Cell B) (i : Nat) :
    writes.foldl (write pack) init i =
      ((writes.lookup i).map (fun v => (pack v, false))).getD (init i) := by
  induction writes generalizing init with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨j, v⟩ := pair
    obtain ⟨fresh, valid⟩ := List.nodup_cons.mp ok
    rw [List.foldl_cons, ih valid, List.lookup_cons]
    by_cases same : i = j
    · subst j
      have miss : rest.lookup i = none := by
        apply List.lookup_eq_none_iff.mpr
        exact fun p hp => bne_iff_ne.mpr (fun e => fresh (List.mem_map.mpr ⟨p, hp, e.symm⟩))
      simp [miss, write]
    · simp [write, same, beq_eq_false_iff_ne.mpr same]

variable {rows : List (Row A)} {p : Row A} {i : Nat}

theorem stored_cell (hit : rows[i]? = some p) (pack : Nat → A → B) (init : Nat → Nat → B)
    (k : Nat) : columns rows pack init k i =
      ((p.lookup k).map (fun v => (pack k v, false))).getD (init k i, true) := by
  rw [columns, scatter _ (List.nodup_range.sublist (write_order rows k)), bucket hit]

theorem missing_key (hit : rows[i]? = some p) (pack : Nat → A → B) (init : Nat → Nat → B)
    (k : Nat) : (columns rows pack init k i).2 = true ↔ k ∉ p.map Prod.fst := by
  rw [stored_cell hit]
  have miss : p.lookup k = none ↔ k ∉ p.map Prod.fst := by
    simp only [List.lookup_eq_none_iff, bne_iff_ne, List.mem_map, not_exists, not_and]
    exact forall_congr' fun _ => forall_congr' fun _ => ne_comm
  rw [← miss]
  cases p.lookup k <;> simp

def read (back : B → A) (cell : Cell B) : Option A :=
  if cell.2 then none else some (back cell.1)

-- A correct mask cannot rescue a lossy cast of a present value.
theorem faithful_cell (hit : rows[i]? = some p) (pack : Nat → A → B) (back : Nat → B → A)
    (init : Nat → Nat → B) (k : Nat) :
    read (back k) (columns rows pack init k i) = p.lookup k ↔
      ∀ v, p.lookup k = some v → back k (pack k v) = v := by
  rw [stored_cell hit]
  cases p.lookup k <;> simp [read]

def recover (names : List Nat) (data : Columns B) (back : Nat → B → A) (i : Nat) : Row A :=
  names.filterMap fun k => (read (back k) (data k i)).map (k, ·)

theorem recovered_keys (names : List Nat) (data : Columns B) (back : Nat → B → A) (i : Nat) :
    ((recover names data back i).map Prod.fst).Sublist names := by
  induction names with
  | nil => simp [recover]
  | cons k ks ih =>
    simp only [recover, List.filterMap_cons] at ih ⊢
    cases read (back k) (data k i) with
    | none => exact ih.cons k
    | some => exact ih.cons_cons k

def Faithful (rows : List (Row A)) (pack : Nat → A → B) (back : Nat → B → A) :=
  ∀ p ∈ rows, ∀ k v, p.lookup k = some v → back k (pack k v) = v

-- A dictionary is recovered up to insertion order. The columns follow
-- first appearance across rows, not necessarily the order within a row.
theorem recover_row (hit : rows[i]? = some p) (ok : Unique p)
    {pack : Nat → A → B} {back : Nat → B → A} (exactValues : Faithful rows pack back)
    (init : Nat → Nat → B) :
    (recover (keys rows) (columns rows pack init) back i).Perm p := by
  have distinct {q : Row A} (h : Unique q) : q.Nodup :=
    List.Pairwise.of_map Prod.fst (fun _ _ neq e => neq (congrArg _ e)) h
  apply (List.perm_ext_iff_of_nodup
    (distinct ((column_keys rows).1.sublist (recovered_keys _ _ _ _))) (distinct ok)).mpr
  rintro ⟨k, v⟩
  have present := List.mem_of_getElem? hit
  have value := (faithful_cell hit pack back init k).mpr (exactValues p present k)
  have pair (names : List Nat) (data : Columns B) :
      (k, v) ∈ recover names data back i ↔ k ∈ names ∧ read (back k) (data k i) = some v := by
    simp [recover, List.mem_filterMap, Option.map_eq_some_iff]
  rw [pair, value, binding ok]
  exact ⟨And.right, fun hv => ⟨((column_keys rows).2 k).mpr
    ⟨p, present, List.mem_map_of_mem hv⟩, hv⟩⟩

-- The row count comes from the score table, even when all dictionaries
-- are empty and no parameter column is produced.
theorem recovered_winner (means : Nat → Option Nat) (order : List Nat)
    (stable : SearchRanks.Stable (SearchRanks.key means) rows.length order)
    (positive : 0 < rows.length) (unique : ∀ r ∈ rows, Unique r)
    {pack : Nat → A → B} {back : Nat → B → A} (exactValues : Faithful rows pack back)
    (init : Nat → Nat → B) (ranks : Nat → Nat) :
    let rank := SearchRanks.table (SearchRanks.key means) order ranks
    ∃ j p, SearchRanks.result rows means order = some (j, p, means j) ∧
      (recover (keys rows) (columns rows pack init) back j).Perm p ∧
      rank j = 1 ∧ ∀ i < j, 1 < rank i := by
  obtain ⟨j, p, result, hit, one, first⟩ :=
    SearchRanks.refit_row rows means order stable positive ranks
  exact ⟨j, p, result, recover_row hit (unique p (List.mem_of_getElem? hit)) exactValues init,
    one, first⟩

-- Homogeneous Python integers: signed words first, unsigned second,
-- otherwise retain the original object. For 64-bit columns half = 2^63.
inductive Storage where
  | signed | unsigned | boxed

def chooseStorage (half : Int) (values : List Int) : Storage :=
  if ∀ v ∈ values, -half ≤ v ∧ v < half then .signed
  else if ∀ v ∈ values, 0 ≤ v ∧ v < 2 * half then .unsigned
  else .boxed

def encode (half : Int) : Storage → Int → Int
  | .signed, v => if v < 0 then 2 * half + v else v
  | _, v => v

def decode (half : Int) : Storage → Int → Int
  | .signed, v => if v < half then v else v - 2 * half
  | _, v => v

theorem integer_storage (half : Int) (values : List Int) (v : Int) (present : v ∈ values) :
    let mode := chooseStorage half values
    let word := encode half mode v
    decode half mode word = v ∧ (mode ≠ .boxed → 0 ≤ word ∧ word < 2 * half) := by
  dsimp only [chooseStorage]
  split
  · rename_i all
    have := all v present
    simp [encode, decode]
    split <;> split <;> omega
  · split
    · rename_i all
      simpa [encode, decode] using all v present
    · simp [encode, decode]

theorem integer_columns (half : Int) (rows : List (Row Int)) :
    let mode := fun k => chooseStorage half ((entries rows k).map Prod.snd)
    Faithful rows (fun k => encode half (mode k)) (fun k => decode half (mode k)) := by
  intro mode p member k v hit
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp member
  have written := (column_entry rows k i v).mpr ⟨p, hi, hit⟩
  exact (integer_storage half _ v (List.mem_map_of_mem (f := Prod.snd) written)).1

-- A distribution may expose a view of a buffer shared across names
-- and draws. S includes both that buffer and the random stream. Copying
-- a logical value is assumed pure; no distributional assumptions are used.
structure Field (S A : Type) where
  key : Nat
  move : S → S
  view : S → A

def advance (s : S) (field : Field S A) := field.move s

def capture : List (Field S A) → S → Row A × S
  | [], s => ([], s)
  | f :: fs, s =>
    let t := f.move s
    let rest := capture fs t
    ((f.key, f.view t) :: rest.1, rest.2)

theorem capture_order (fields : List (Field S A)) (s : S) :
    (capture fields s).1.map Prod.fst = fields.map Field.key ∧
      (capture fields s).2 = fields.foldl advance s := by
  induction fields generalizing s with
  | nil => simp [capture]
  | cons f fs ih => simp [capture, advance, (ih (f.move s)).1, (ih (f.move s)).2]

theorem capture_at (fields : List (Field S A)) (s : S) (j : Nat) (f : Field S A)
    (hit : fields[j]? = some f) :
    (capture fields s).1[j]? =
      some (f.key, f.view (f.move ((fields.take j).foldl advance s))) := by
  induction fields generalizing j s with
  | nil => simp at hit
  | cons g gs ih =>
    cases j with
    | zero =>
      have eq : g = f := Option.some.inj hit
      subst g
      rfl
    | succ j => exact ih (g.move s) j hit

-- Choosing the next dictionary also advances the shared stream. Its
-- fields are given in the order the sampler visits them (sorted names).
abbrev Choose (S A : Type) := S → List (Field S A) × S

def replay (choose : Choose S A) : Nat → S → S
  | 0, s => s
  | n+1, s =>
    let (fields, t) := choose s
    replay choose n (fields.foldl advance t)

def sample (choose : Choose S A) : Nat → S → List (Row A) × S
  | 0, s => ([], s)
  | n+1, s =>
    let (fields, t) := choose s
    let (p, u) := capture fields t
    let rest := sample choose n u
    (p :: rest.1, rest.2)

theorem sample_stream (choose : Choose S A) (n : Nat) (s : S) :
    (sample choose n s).1.length = n ∧ (sample choose n s).2 = replay choose n s := by
  induction n generalizing s with
  | zero => simp [sample, replay]
  | succ n ih =>
    have moved := (capture_order (choose s).1 (choose s).2).2
    simp only [sample, replay, moved, List.length_cons, (ih _).1, (ih _).2, and_self]

theorem sample_at (choose : Choose S A) (n : Nat) (s : S) (i : Nat) (inside : i < n) :
    let picked := choose (replay choose i s)
    (sample choose n s).1[i]? = some (capture picked.1 picked.2).1 := by
  induction n generalizing i s with
  | zero => omega
  | succ n ih =>
    cases i with
    | zero => rfl
    | succ i =>
      have moved := (capture_order (choose s).1 (choose s).2).2
      simp only [sample, replay, moved, List.getElem?_cons_succ]
      exact ih _ i (by omega)

theorem sampled_field (choose : Choose S A) (n : Nat) (s : S) (i : Nat) (inside : i < n)
    (j : Nat) (f : Field S A) :
    let picked := choose (replay choose i s)
    picked.1[j]? = some f →
      ((sample choose n s).1[i]?).bind (fun p => p[j]?) =
        some (f.key, f.view (f.move ((picked.1.take j).foldl advance picked.2))) := by
  intro picked hit
  rw [sample_at choose n s i inside, Option.bind_some]
  exact capture_at _ _ _ _ hit

end ParameterTable
