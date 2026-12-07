---
name: "clean-code-practices"
description: "Write, review and refactor code to be clean, readable, efficient, maintainable and scalable. Use for any coding, code review, refactoring or design task, even when quality isn't mentioned."
---

# Clean Code Practices

A consolidated set of practices for producing code that is easy to read, change, test, run efficiently and grow. It distills widely respected sources: Google's Engineering Practices and style guides, PEP 8, Martin Fowler (Refactoring, YAGNI, Technical Debt, Test Pyramid, MonolithFirst), *The Pragmatic Programmer* (DRY), Robert C. Martin (SOLID), Donald Knuth on optimization, the Twelve-Factor App, OWASP and DORA research.

The single idea underneath all of it: **code is read far more often than it is written, and it will change.** Optimize for the next person who has to understand and modify it (often the user, months later). Clarity beats cleverness; simple beats general; small, verified steps beat big rewrites.

These are principles, not laws. When a principle and the situation disagree, use judgment and say briefly why you chose the trade-off.

---

## How to use this skill

### 1. Before writing code

- **Respect the existing codebase first.** Read the surrounding code and match its conventions (naming, structure, error handling, test style, formatter). Consistency within a function or module matters most, then within the project, then with external style guides. Do not "fix" style in unrelated code as part of a feature change.
- **Clarify the actual problem.** Solve what is needed now, not what might be needed later (see YAGNI below). If requirements are ambiguous in a way that changes the design, ask.
- **Pick the simplest design that works**, with the right algorithm and data structures for the expected data size.

### 2. While writing code

Apply the practices in the sections below. The most frequently relevant ones:
- Descriptive names; small functions that do one thing.
- No speculative abstractions or features.
- Validate inputs at trust boundaries; keep secrets out of code.
- Write or update tests alongside the code.

### 3. Before handing the code over

Run the **self-review checklist** at the end of this file. Fix what you can; mention any deliberate trade-off or known limitation in one or two sentences rather than hiding it.

### 4. When asked to review code

Follow the "Reviewing code" section: design first, then correctness, then the rest; prioritize findings by severity; suggest concrete fixes.

---

## 1. Readability

**Why:** most of a program's lifetime cost is in reading and modifying it. Readable code reduces bugs and onboarding time.

- **Names carry meaning.** Use names that say what something is or does (`unpaid_invoices`, `calculate_shipping_cost`) rather than `data`, `tmp`, `doIt`. A good name removes the need for a comment. Length should match scope: short names for tiny scopes, descriptive names for wide ones.
- **Functions do one thing** at one level of abstraction. If you need "and" to describe a function, consider splitting it. Prefer few parameters; group related ones into an object/struct.
- **Make the happy path obvious.** Use guard clauses / early returns instead of deep nesting.
- **Avoid magic values.** Replace unexplained literals with named constants.
- **Comments explain *why*, not *what*.** The code shows what it does; comments should capture intent, constraints, non-obvious decisions, and why a seemingly odd approach is correct. Before writing a comment that explains *what* a line does, try an explaining variable or a better name instead.
- **Keep docs next to and in sync with code.** Update docstrings, READMEs and comments in the same change that alters behavior; stale docs are worse than none.
- **Automate style.** Use the project's formatter and linter (e.g., Black/Ruff, Prettier/ESLint, gofmt, rustfmt) so style never needs human debate.
- **Prefer the idiomatic construct** of the language over clever tricks that an average team member would find hard to maintain.

```python
# Before: what does this do, and why 0.1 and 5?
final = (n * p) - min(5, n) * p * 0.1

# After: names carry the meaning; the comment explains the business rule
MAX_DISCOUNTED_ITEMS = 5
DISCOUNT_RATE = 0.10  # Promo rule: 10% off, capped at the first 5 items

subtotal = item_count * unit_price
discount = min(MAX_DISCOUNTED_ITEMS, item_count) * unit_price * DISCOUNT_RATE
final_price = subtotal - discount
```

---

## 2. Simplicity: KISS, YAGNI, DRY

**Why:** every line must be maintained and is a potential bug. Unneeded generality is complexity paid for now with uncertain return.

- **KISS.** Choose the most straightforward solution that meets the requirements.
- **YAGNI (You Aren't Gonna Need It).** Implement features and abstractions when they are actually needed, not when you foresee them. Watch for over-engineering: plugin systems with one plugin, config options nobody asked for, interfaces with a single implementation "just in case".
  - Important nuance: YAGNI applies to *features and speculative capabilities*, **not** to practices that make code easier to change. It is never an excuse to skip tests, skip refactoring, or write messy code.
- **DRY (Don't Repeat Yourself).** Every piece of *knowledge* (a business rule, a constant, a schema) should have a single authoritative representation, so a change happens in one place.
  - DRY is about duplicated knowledge, not code that merely looks similar. Two snippets that look alike but change for different reasons are not duplication.
  - Use the **rule of three**: tolerate a second copy; abstract on the third. A wrong abstraction is more expensive than duplication.

---

## 3. Design: cohesion, coupling and SOLID

**Why:** software that must evolve tends to become rigid and fragile unless its parts are focused and loosely connected.

- **High cohesion, low coupling.** Each module/component should be self-contained with a single, well-defined purpose; changes in one area should not ripple into unrelated ones.
- **SOLID** (most relevant in object-oriented code, but the ideas generalize):
  - **S — Single Responsibility:** a module has one reason to change.
  - **O — Open/Closed:** extend behavior by adding code, not by editing stable code (e.g., via polymorphism or strategies) — but only once variation actually exists.
  - **L — Liskov Substitution:** subtypes must work anywhere their base type is expected without surprising callers.
  - **I — Interface Segregation:** prefer small, specific interfaces over large general ones.
  - **D — Dependency Inversion:** depend on abstractions at boundaries (I/O, databases, external services) so core logic is testable and replaceable.
- **Separate pure logic from side effects.** Keep business rules in functions that take inputs and return outputs; push I/O, time, randomness and network calls to the edges. This makes code easier to test and reason about.
- **Prefer composition over inheritance** unless there is a genuine "is-a" relationship.
- **Handle errors deliberately.** Fail fast on invalid state, don't swallow exceptions silently, and give errors messages that help diagnose the problem (without leaking secrets).

---

## 4. Refactoring and technical debt

**Why:** internal quality ("cruft" removed) is what keeps adding features cheap. Debt's interest is the extra effort every future change costs.

- **Refactoring** = improving structure in small steps *without changing external behavior*, verified by tests after each step.
- **Recognize code smells** — surface signs of deeper problems: duplicated knowledge, long functions, large classes, long parameter lists, feature envy (a function that mostly uses another object's data), shotgun surgery (one change touches many files), divergent change (one module changes for many reasons), primitive obsession, and speculative generality.
- **Pay debt down gradually**, prioritizing code that changes often (high interest). Messy but stable code can often be left alone.
- **Keep refactors separate from behavior changes** (separate commits/PRs when possible) so each is easy to review and revert.
- **Leave the code a little better than you found it** — within the scope of the change you are making.

---

## 5. Testing

**Why:** tests are the safety net that makes refactoring and scaling possible.

- **Follow the test pyramid:** many fast unit tests, fewer integration/service tests, very few end-to-end/UI tests. Push each test as far down the pyramid as it can usefully go.
- **Ship tests with the code** they cover. A good test fails when the code is broken and passes only when it works; it does not depend on implementation details.
- **Name tests by behavior** (`test_rejects_negative_quantity`), use the Arrange–Act–Assert structure, and keep each test focused on one behavior.
- **Cover edge cases:** empty inputs, boundaries, invalid data, error paths, concurrency where relevant.
- **Keep tests deterministic and fast.** Isolate time, randomness and network; avoid sleeping in tests.

---

## 6. Efficiency and performance

**Why:** Knuth's full point was to forget small efficiencies about 97% of the time, *but not to miss the critical 3%*. Premature optimization means optimizing before measurement shows a bottleneck — not ignoring performance altogether.

- **Get the big decisions right up front:** algorithmic complexity and data structures (e.g., a set/dict lookup instead of a nested loop over lists) are not premature optimization.
- **Avoid known performance anti-patterns:** N+1 database queries, network or disk calls inside tight loops, loading entire large datasets into memory when streaming works, repeated expensive computations that could be cached.
- **Measure before micro-optimizing.** Use a profiler or benchmarks to find the hot spots; optimize those, and re-measure.
- **Don't trade away readability** for unmeasured gains. If an optimization makes code harder to read, isolate it and comment why it exists.

---

## 7. Scalability and architecture

**Why:** systems that scale are those whose parts are loosely coupled, stateless where possible and configurable without code changes.

- **Twelve-Factor principles** for services: one codebase in version control with many deploys; explicitly declared and isolated dependencies; **configuration in the environment** (never hard-coded); backing services (DBs, queues, caches) treated as attached resources; strict separation of build, release and run; **stateless processes** (state lives in backing services); fast startup and graceful shutdown; dev/prod parity; logs as event streams to stdout.
- **Loosely coupled architecture** lets teams change, test and deploy parts independently.
- **Start with a well-modularized monolith** unless there is a clear, present reason (independent scaling, separate team ownership, different deployment cadence) and team experience for microservices. Clean internal module boundaries make later extraction possible.
- **Design for change at the boundaries:** stable, versioned interfaces/APIs; avoid leaking internal data structures.
- **Make it observable:** structured logs, meaningful metrics and traces for code that runs in production.
- **Keep dependencies few and up to date.**

---

## 8. Security by default

**Why:** most common vulnerabilities come from a small set of coding mistakes that are cheap to prevent while writing code and expensive to fix later.

- **Validate all input on the trusted side** (server, not client): type, length, range, format, using allow-lists where possible.
- **Encode output for its context** (HTML, SQL, shell, etc.) and **use parameterized queries** — never build SQL or shell commands by string concatenation with untrusted data.
- **Keep secrets out of code and repos.** Read credentials from the environment or a secret store; never log them.
- **Apply least privilege** to accounts, tokens and file permissions; enforce access control on every request server-side.
- **Use vetted libraries** for cryptography, authentication and session handling — don't roll your own.
- **Handle errors safely:** generic messages to users, detailed (but secret-free) logs internally.
- **Keep dependencies patched** and prefer well-maintained packages.
- Reference points: OWASP Top 10, OWASP Developer Guide / Cheat Sheet Series, NIST SSDF.

---

## 9. Changes, commits and collaboration

**Why:** small, focused changes are reviewed faster, have fewer bugs, are easier to merge and cheaper to roll back.

- **Make small, focused changes** — one conceptual change per commit/PR ("small" means focused, not just few lines). When in doubt, split.
- **Write descriptive commit/PR messages:** what changed and *why*. "Fix bug" is not a description.
- **Include tests and doc updates** in the same change.
- **Integrate continuously:** keep the main branch releasable, merge often, and let automated CI run tests, linters and security checks.

---

## Reviewing code

When the user asks for a review (or you review your own output):

1. **Understand the intent first** — read the description/context; does the change make sense at all?
2. **Design** — is it appropriate for the system? Over-engineered? Right place for this logic?
3. **Correctness** — does it do what's intended? Edge cases, error handling, concurrency, security.
4. **Tests** — present, meaningful, at the right level?
5. **Readability** — names, structure, comments explaining why.
6. **Consistency** with the codebase's conventions.

Report findings grouped by severity so the user can act on what matters:
- **Must fix:** bugs, security issues, data loss risks, broken contracts.
- **Should fix:** design problems, missing tests, significant readability or performance issues.
- **Nit / optional:** minor style or naming preferences.

For each finding, point to the location, explain the problem and its consequence, and suggest a concrete fix (ideally with a snippet). Don't block on personal preference: if several approaches are equally valid, accept the author's. Acknowledge what is done well, briefly.

---

## When principles conflict

- **Readability vs. performance:** default to readability; optimize only measured hot spots and isolate/comment the optimized code.
- **DRY vs. simplicity:** prefer a little duplication over a premature or wrong abstraction (rule of three).
- **YAGNI vs. extensibility:** don't build speculative features, but do keep code clean and modular so future changes are cheap.
- **Style guide vs. existing code:** follow the existing project's conventions; propose style changes separately.
- **Ideal vs. user constraints:** if the user asks for a quick script or prototype, scale the rigor down (still readable and safe) and mention what would be needed for production.

---

## Self-review checklist

Before presenting code, check:

- [ ] It solves the stated problem — no more, no less (no speculative features).
- [ ] Names are descriptive; functions are small and do one thing; nesting is shallow.
- [ ] No duplicated knowledge (constants, rules) and no premature abstractions.
- [ ] Comments explain *why*; docs updated where behavior changed.
- [ ] Errors are handled explicitly with useful messages; nothing silently swallowed.
- [ ] Inputs validated at boundaries; queries parameterized; no secrets in code or logs.
- [ ] Appropriate algorithm/data structures; no N+1 queries or I/O in tight loops.
- [ ] Config comes from the environment; services are stateless where relevant.
- [ ] Tests cover main behavior and edge cases and run fast and deterministically.
- [ ] Consistent with the project's existing conventions and formatter.
- [ ] Any deliberate trade-off or limitation is briefly stated to the user.

---

## Sources

- Google Engineering Practices (code review, small CLs): https://google.github.io/eng-practices/
- Google Style Guides: https://google.github.io/styleguide/
- PEP 8 – Style Guide for Python Code: https://peps.python.org/pep-0008/
- Martin Fowler — Refactoring (2nd ed.), Yagni, TechnicalDebt, TestPyramid, The Practical Test Pyramid, MonolithFirst: https://martinfowler.com
- Hunt & Thomas — *The Pragmatic Programmer* (DRY, orthogonality)
- Robert C. Martin — *Design Principles and Design Patterns* (SOLID)
- Donald Knuth — *Structured Programming with go to Statements* (1974)
- The Twelve-Factor App: https://12factor.net
- OWASP Developer Guide and Cheat Sheet Series: https://owasp.org
- DORA capabilities (Google Cloud): https://cloud.google.com/architecture/devops
- AWS Well-Architected Framework, Performance Efficiency pillar