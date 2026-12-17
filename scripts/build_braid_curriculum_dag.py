#!/usr/bin/env python3
"""
Build Unified K->College (Ages 4-22) Physics & Computer Science Prerequisite DAG for Braid.

Merges:
  1. Upstream Marble `os-taxonomy` (1,810 K-8 micro-topics, 3,796 prerequisite edges)
  2. Braid High School (Grades 9-12, ages 14-18) + Undergraduate Physics & CS Major
     + Core Rhetoric/Epistemology extension (~190 atomic micro-topics, ~500+ edges),
     wired directly onto verified `mt_*` Marble frontier nodes!

Validates zero cycles, zero dangling references, computes exact global topological depth
and transitive downstream centrality across the entire ~2,000-node DAG, and exports:
  - data/taxonomy/braid_k22_physics_cs_dag.json
  - data/taxonomy/braid_k22_waves.json
"""
import collections
import json
import os
from typing import Dict, List, Tuple

UPSTREAM_TOPICS = "/home/m/Code/Braid/data/taxonomy/upstream/topics.json"
UPSTREAM_DEPS = "/home/m/Code/Braid/data/taxonomy/upstream/dependencies.json"
OUT_DAG = "/home/m/Code/Braid/data/taxonomy/braid_k22_physics_cs_dag.json"
OUT_WAVES = "/home/m/Code/Braid/data/taxonomy/braid_k22_waves.json"


def node(
    nid: str,
    subject: str,
    domain: str,
    name: str,
    age_s: int,
    age_e: int,
    tier: str,
    ntype: str,
    art: str,
    desc: str,
    evidence: List[str],
    prompt: str,
    prereqs: List[Tuple[str, str, str]],
) -> Tuple[dict, List[dict]]:
    t = {
        "id": nid,
        "type": ntype,
        "subject": subject,
        "domain": domain,
        "name": name,
        "description": desc,
        "ageRangeStart": age_s,
        "ageRangeEnd": age_e,
        "tier": tier,
        "liberal_art": art,
        "source": "braid_k22_physics_cs",
        "evidence": evidence,
        "assessmentPrompt": prompt,
        "standards": [],
    }
    edges = [
        {"topicId": nid, "prerequisiteId": pid, "strength": strength, "reason": reason}
        for pid, strength, reason in prereqs
    ]
    return t, edges


def build_extension() -> Tuple[List[dict], List[dict]]:
    specs = [
        # =====================================================================
        # 1. HIGH SCHOOL MATHEMATICS (Ages 14-18) — Bridging from Marble mt_*
        # =====================================================================
        node("br_m_ineq", "Mathematics", "Algebra II", "Inequalities & Absolute Value", 14, 15, "high_school", "PROCEDURAL", "art3_arithmetic",
             "Solve linear, compound, and absolute-value inequalities on the real line and represent solution sets in interval notation.",
             ["Solve compound and absolute-value inequalities", "Represent solution sets in interval notation"],
             "Solve |2x - 5| <= 9 and explain why multiplying by a negative flips the inequality.",
             [("mt_mqgu72aCMz", "hard", "Extends equation solving to ordered inequalities"),
              ("mt_uDJY0X0hgo", "hard", "Requires signed number ordering")]),

        node("br_m_exp_rad", "Mathematics", "Algebra II", "Rational Exponents & Radicals", 14, 15, "high_school", "PROCEDURAL", "art3_arithmetic",
             "Extend integer exponents to negative and rational powers, simplifying radical and exponential expressions using exponent laws.",
             ["Rewrite radicals as fractional powers", "Simplify expressions with negative and rational exponents"],
             "Simplify (8^(2/3) * 4^(-1/2)) and explain why a^(1/n) is the n-th root.",
             [("mt_bO-njVOige", "hard", "Generalizes integer powers of ten"),
              ("mt_gNUE4B3vuk", "hard", "Requires arithmetic with signed fractions")]),

        node("br_m_poly", "Mathematics", "Algebra II", "Polynomials, Roots & Factoring", 14, 16, "high_school", "CONCEPTUAL", "art3_arithmetic",
             "Analyze polynomial algebra, division, Remainder/Factor Theorems, root multiplicity, and end behavior.",
             ["Divide polynomials and relate factors to zeros", "Sketch polynomial behavior from root multiplicities"],
             "If P(3) = 0 for a cubic polynomial P(x), what does the Factor Theorem guarantee?",
             [("mt_uESbzWCZIq", "hard", "Extends factoring algebraic expressions"),
              ("mt_GZuoYaDdWd", "hard", "Generalizes quadratic functions to higher degree")]),

        node("br_m_quad_comp", "Mathematics", "Algebra II", "Quadratic Formula, Discriminant & Complex Numbers", 14, 16, "high_school", "CONCEPTUAL", "art3_arithmetic",
             "Derive the quadratic formula by completing the square, classify roots via the discriminant, and operate in the complex plane C.",
             ["Complete the square and interpret b^2 - 4ac", "Add, multiply, and conjugate complex numbers a + bi"],
             "Solve x^2 + 2x + 5 = 0 over C and plot the roots on the complex plane.",
             [("mt_GZuoYaDdWd", "hard", "Connects parabolic roots to algebraic solutions"),
              ("br_m_exp_rad", "hard", "Uses square roots of negative numbers")]),

        node("br_m_func", "Mathematics", "Precalculus", "Functions, Composition & Inverses", 14, 16, "high_school", "CONCEPTUAL", "art3_arithmetic",
             "Treat functions as maps between domains and codomains; analyze injectivity, surjectivity, composition f(g(x)), and inverse functions.",
             ["Determine domain, range, and invertibility", "Compute compositions and inverse formulas"],
             "Why must a function be one-to-one on its domain to admit an inverse function?",
             [("mt_WBdHkc2HTf", "hard", "Abstracts linear graphs into general maps"),
              ("br_m_ineq", "soft", "Uses interval notation for domains")]),

        node("br_m_exp_log", "Mathematics", "Precalculus", "Exponential & Logarithmic Functions", 15, 17, "high_school", "CONCEPTUAL", "art3_arithmetic",
             "Understand exponential growth/decay, Euler's number e, logarithms as inverse exponentials, and log laws for solving equations.",
             ["Convert between exponential and logarithmic forms", "Model continuous growth/decay with e^(kt)"],
             "Solve 3 * 2^(x-1) = 48 using logarithms and explain why log(ab) = log(a) + log(b).",
             [("br_m_exp_rad", "hard", "Extends rational powers to real exponents"),
              ("br_m_func", "hard", "Defines log as the inverse of exp")]),

        node("br_m_trig_unit", "Mathematics", "Precalculus", "Unit Circle Trigonometry, Radians & Identities", 15, 17, "high_school", "REPRESENTATIONAL", "art4_geometry",
             "Extend right-triangle trig to radian measure on the unit circle, periodic waveforms, Pythagorean/angle-sum identities, and inverse trig.",
             ["Convert degrees/radians and evaluate unit-circle values", "Prove and apply sin^2 + cos^2 = 1 and angle-addition formulas"],
             "Derive cos(2x) from cos(x + y) and explain why radians make arc length s = r*theta.",
             [("mt_KB_Czd7RQH", "hard", "Generalizes right-triangle ratios to all angles"),
              ("mt_svFa6_mjO_", "hard", "Links arc length to circumference"),
              ("mt_1VmTUxBrNd", "hard", "Pythagoras gives sin^2 + cos^2 = 1")]),

        node("br_m_vec_2d3d", "Mathematics", "Precalculus", "Euclidean Vectors, Dot & Cross Products", 15, 17, "high_school", "REPRESENTATIONAL", "art4_geometry",
             "Represent magnitude-direction quantities in R^2 and R^3; compute vector addition, projections, dot products, and 3D cross products.",
             ["Decompose vectors into orthogonal components", "Interpret dot product as projection and cross product as oriented area"],
             "Given u and v in R^3, when is u . v = 0 vs u x v = 0?",
             [("mt_K0Y15w48SY", "hard", "Extends coordinate translations to vector algebra"),
              ("br_m_trig_unit", "hard", "Uses cos/sin for dot and cross magnitudes")]),

        node("br_m_euclid_proof", "Mathematics", "Geometry", "Deductive Euclidean Geometry & Formal Proof", 14, 16, "high_school", "CONCEPTUAL", "art4_geometry",
             "Construct axiomatic proofs of triangle congruence, similarity, circle theorems, and geometric invariants from explicit postulates.",
             ["Write complete deductive proofs using axioms and theorems", "Distinguish converse, inverse, and contrapositive"],
             "Prove that an angle inscribed in a semicircle is always a right angle.",
             [("mt_167X6Ax8P7", "hard", "Uses triangle congruence criteria"),
              ("mt_J03RFlVdas", "hard", "Uses polygon angle-sum theorems"),
              ("mt_1VmTUxBrNd", "soft", "Connects metric and synthetic geometry")]),

        node("br_m_conics_polar", "Mathematics", "Precalculus", "Conic Sections, Parametric & Polar Curves", 15, 17, "high_school", "REPRESENTATIONAL", "art4_geometry",
             "Represent ellipses, parabolas, hyperbolas, and orbital trajectories in Cartesian, parametric, and polar coordinates.",
             ["Convert between Cartesian and polar coordinates", "Identify eccentricity of circles, ellipses, parabolas, and hyperbolas"],
             "Write an ellipse in polar form with a focus at the origin and interpret eccentricity e.",
             [("br_m_trig_unit", "hard", "Polar conversion requires cos/sin"),
              ("br_m_poly", "soft", "Uses quadratic curves")]),

        node("br_m_comb", "Mathematics", "Discrete Math", "Combinatorics, Permutations & Binomial Theorem", 15, 17, "high_school", "PROCEDURAL", "art3_arithmetic",
             "Count structured outcomes via product/sum rules, permutations, combinations, binomial coefficients, and inclusion-exclusion.",
             ["Distinguish ordered permutations from unordered combinations", "Expand (a+b)^n and prove Pascal's identity combinatorially"],
             "Why does C(n, k) = C(n-1, k-1) + C(n-1, k) hold by a double-counting argument?",
             [("mt_GDtFU5fyUv", "hard", "Formalizes counting paths in probability trees"),
              ("mt_xhoOWnhtHq", "soft", "Uses multiplicative structure of integers")]),

        node("br_m_seq_ind", "Mathematics", "Precalculus", "Sequences, Series & Mathematical Induction", 15, 17, "high_school", "CONCEPTUAL", "art3_arithmetic",
             "Sum arithmetic and geometric series, analyze convergence of infinite geometric sums, and prove statements for all n via induction.",
             ["Evaluate finite and infinite geometric series", "Construct base-case and inductive-step proofs"],
             "Prove by induction that 1 + 2 + ... + n = n(n+1)/2 and explain when sum r^k converges.",
             [("mt_yXO7lQ9Yn7", "hard", "Formalizes sequence generation rules"),
              ("br_m_euclid_proof", "soft", "Transfers deductive proof structure")]),

        node("br_m_limits", "Mathematics", "Calculus I", "Limits, Continuity & Asymptotics", 16, 18, "high_school", "CONCEPTUAL", "art4_geometry",
             "Define limits formally and intuitively, evaluate indeterminate forms, classify discontinuities, and apply the Intermediate Value Theorem.",
             ["Evaluate algebraic and trigonometric limits", "Distinguish pointwise value from limiting behavior"],
             "Explain why sin(x)/x -> 1 as x -> 0 even though the expression is undefined at x = 0.",
             [("br_m_func", "hard", "Requires function behavior near boundary points"),
              ("br_m_trig_unit", "hard", "Needed for trig limits"),
              ("br_m_exp_log", "hard", "Needed for exponential/log limits")]),

        node("br_m_diff_calc", "Mathematics", "Calculus I", "Differential Calculus: Rates, Chain Rule & Optimization", 16, 18, "high_school", "PROCEDURAL", "art4_geometry",
             "Define the derivative as instantaneous rate/linearization; master product, quotient, chain rules, implicit differentiation, and extrema.",
             ["Differentiate composite functions via chain rule", "Use first/second derivatives for optimization and linear approximation"],
             "Derive the derivative of ln(f(x)) and find the rectangle of max area inscribed in a unit circle.",
             [("br_m_limits", "hard", "Derivative is the limit of the difference quotient"),
              ("br_m_poly", "hard", "Applies power/polynomial differentiation")]),

        node("br_m_int_calc", "Mathematics", "Calculus II", "Integral Calculus & Fundamental Theorem of Calculus", 16, 18, "high_school", "CONCEPTUAL", "art4_geometry",
             "Define Riemann sums and definite integrals, connect differentiation and accumulation via FTC, and integrate via substitution and parts.",
             ["Interpret definite integrals as signed accumulation", "Apply u-substitution, integration by parts, and FTC"],
             "Explain why d/dx integral_a^x f(t) dt = f(x) and compute integral x e^x dx.",
             [("br_m_diff_calc", "hard", "Antiderivatives invert differentiation"),
              ("mt_tAJH5BrpOx", "soft", "Generalizes area and volume formulas")]),

        node("br_m_taylor", "Mathematics", "Calculus II", "Taylor Series, Convergence & Euler's Formula", 17, 18, "high_school", "CONCEPTUAL", "art4_geometry",
             "Approximate smooth functions locally by Taylor polynomials, test series convergence, and derive e^(i*theta) = cos(theta) + i*sin(theta).",
             ["Compute Taylor expansions for e^x, sin(x), cos(x), ln(1+x)", "Derive Euler's identity from power series"],
             "Use Taylor series for e^(ix), cos(x), and sin(x) to derive Euler's formula.",
             [("br_m_int_calc", "hard", "Uses higher derivatives and remainder bounds"),
              ("br_m_seq_ind", "hard", "Uses infinite series convergence"),
              ("br_m_quad_comp", "hard", "Evaluates series on imaginary arguments")]),

        # =====================================================================
        # 2. COLLEGE MATHEMATICS FOR PHYSICS & CS (Ages 18-22)
        # =====================================================================
        node("br_m_disc_logic", "Mathematics", "Discrete Mathematics", "Propositional & First-Order Logic", 18, 19, "college_lower", "CONCEPTUAL", "art1_logic",
             "Formalize truth tables, logical equivalences, quantifiers (forall/exists), natural deduction, and soundness vs completeness.",
             ["Negate nested quantified statements accurately", "Translate English claims into first-order logic and verify validity"],
             "Negate 'for every epsilon > 0 there exists delta > 0 such that P(x) implies Q(x)'.",
             [("br_m_euclid_proof", "hard", "Abstracts geometric deduction into formal logic"),
              ("mt_gMSFymQlrW", "soft", "Formalizes argument evaluation")]),

        node("br_m_sets_rel", "Mathematics", "Discrete Mathematics", "Sets, Relations, Equivalence Classes & Cardinality", 18, 19, "college_lower", "CONCEPTUAL", "art1_logic",
             "Work with set algebra, power sets, equivalence relations, partial orders, bijections, and countable vs uncountable infinity (Cantor).",
             ["Verify reflexivity/symmetry/transitivity and quotient sets", "Use Cantor diagonalization to prove |R| > |N|"],
             "Prove that the set of all infinite binary sequences is uncountable.",
             [("br_m_disc_logic", "hard", "Quantifiers define set membership and relations"),
              ("br_m_func", "hard", "Bijections define cardinality")]),

        node("br_m_num_theory", "Mathematics", "Discrete Mathematics", "Number Theory & Modular Arithmetic", 18, 20, "college_lower", "PROCEDURAL", "art3_arithmetic",
             "Master divisibility, Euclidean/Extended GCD, congruences mod n, Fermat's Little Theorem, Euler's totient, and Chinese Remainder Theorem.",
             ["Compute modular inverses via Extended Euclidean Algorithm", "Apply Fermat/Euler theorems to modular exponentiation"],
             "When does a*x = 1 (mod m) have a solution, and how do you compute x?",
             [("mt_xhoOWnhtHq", "hard", "Extends prime factorization and divisibility"),
              ("br_m_seq_ind", "hard", "Uses strong induction for fundamental theorem of arithmetic")]),

        node("br_m_graph_theory", "Mathematics", "Discrete Mathematics", "Graph Theory: Connectivity, Trees & Planarity", 18, 20, "college_lower", "REPRESENTATIONAL", "art4_geometry",
             "Analyze directed/undirected graphs, paths, cycles, trees, DAG topological orderings, bipartiteness, matchings, and Euler's formula.",
             ["Prove every finite DAG admits a topological ordering", "Relate degree sums, spanning trees, and cut/cycle properties"],
             "Prove that a graph is bipartite if and only if it contains no odd-length cycle.",
             [("br_m_sets_rel", "hard", "Graphs are relations on finite sets"),
              ("br_m_comb", "hard", "Uses counting arguments on degrees and paths")]),

        node("br_m_linalg_vs", "Mathematics", "Linear Algebra", "Vector Spaces, Linear Independence & Basis", 18, 19, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Abstract R^n to general vector spaces over R or C; understand span, linear independence, basis, dimension, and subspaces.",
             ["Determine basis and dimension of column/null spaces", "Verify vector space axioms for function and polynomial spaces"],
             "State the Rank-Nullity Theorem and interpret it geometrically for a linear map R^3 -> R^2.",
             [("br_m_vec_2d3d", "hard", "Generalizes geometric vectors in R^2/R^3"),
              ("mt_mqgu72aCMz", "hard", "Gaussian elimination solves linear systems")]),

        node("br_m_linalg_maps", "Mathematics", "Linear Algebra", "Matrices as Linear Maps, Determinants & Change of Basis", 18, 19, "college_lower", "REPRESENTATIONAL", "art4_geometry",
             "Connect matrices to basis-dependent representations of linear operators; interpret determinants as signed volume scaling and invertibility.",
             ["Change operator representations via P^(-1) A P", "Compute determinants and relate det(A)=0 to singular maps"],
             "Why does det(AB) = det(A)det(B) geometrically, and why is trace basis-invariant?",
             [("br_m_linalg_vs", "hard", "Requires basis and subspace structure")]),

        node("br_m_linalg_eig", "Mathematics", "Linear Algebra", "Eigenvalues, Diagonalization & Spectral Theorem", 18, 20, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Find invariant subspaces via characteristic polynomials; diagonalize operators and prove real symmetric / Hermitian matrices have orthogonal real eigenbases.",
             ["Compute eigenvalues/eigenvectors and powers A^k", "Apply the Spectral Theorem to symmetric and Hermitian operators"],
             "Why are eigenvectors of a Hermitian matrix corresponding to distinct eigenvalues orthogonal?",
             [("br_m_linalg_maps", "hard", "Uses determinants and similarity transforms"),
              ("br_m_quad_comp", "hard", "Characteristic polynomials can have complex roots")]),

        node("br_m_linalg_svd", "Mathematics", "Linear Algebra", "Inner Product Spaces, Orthogonality, Least Squares & SVD", 18, 20, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Use Gram-Schmidt orthogonalization, orthogonal projections, normal equations, and Singular Value Decomposition A = U Sigma V^T for low-rank approximation.",
             ["Compute orthogonal projections and least-squares fits", "Interpret singular values as principal axes and optimal rank-k truncation"],
             "How does SVD relate to the eigendecomposition of A^T A and Eckart-Young low-rank optimality?",
             [("br_m_linalg_eig", "hard", "SVD derives from symmetric eigendecomposition of A^T A")]),

        node("br_m_multivar_diff", "Mathematics", "Multivariable Calculus", "Partial Derivatives, Gradients, Jacobians & Hessians", 18, 19, "college_lower", "PROCEDURAL", "art4_geometry",
             "Differentiate multivariable scalar and vector fields; compute directional derivatives, Jacobians, multivariable chain rule, and Lagrange multipliers.",
             ["Compute gradients, Jacobians, and Hessians", "Solve constrained optimization problems with Lagrange multipliers"],
             "Why is the gradient always orthogonal to level sets, and how does that yield Lagrange multipliers?",
             [("br_m_diff_calc", "hard", "Extends 1D derivatives to R^n"),
              ("br_m_vec_2d3d", "hard", "Uses dot products and tangent vectors"),
              ("br_m_linalg_maps", "soft", "Jacobian is the best linear approximation")]),

        node("br_m_vec_calc", "Mathematics", "Multivariable Calculus", "Vector Calculus: Divergence, Curl, Stokes & Gauss Theorems", 18, 20, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Evaluate multiple, line, and surface integrals; unify Fundamental Theorem of Calculus, Green's, Stokes', and Divergence theorems.",
             ["Compute flux and circulation integrals", "Apply Divergence and Stokes theorems to convert boundary and bulk integrals"],
             "Explain the physical meaning of div(F) and curl(F), and why div(curl(F)) = 0 identically.",
             [("br_m_multivar_diff", "hard", "Uses partial derivatives and Jacobians"),
              ("br_m_int_calc", "hard", "Extends 1D integration to regions and manifolds")]),

        node("br_m_ode", "Mathematics", "Differential Equations", "Ordinary Differential Equations & Phase Portraits", 18, 20, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Solve separable, linear first/second-order ODEs and coupled linear systems via matrix exponentials; analyze equilibria and phase-plane stability.",
             ["Solve damped/driven linear oscillators", "Classify fixed points (sinks, sources, saddles, centers) from eigenvalues"],
             "How do the eigenvalues of A determine whether x' = Ax spirals into a stable fixed point?",
             [("br_m_int_calc", "hard", "Requires integration techniques"),
              ("br_m_linalg_eig", "hard", "Coupled linear systems decouple in the eigenbasis"),
              ("br_m_taylor", "soft", "Connects e^(At) to power series")]),

        node("br_m_fourier", "Mathematics", "Analysis", "Fourier Series, Fourier Transforms & Convolutions", 19, 21, "college_lower", "REPRESENTATIONAL", "art5_harmonics",
             "Decompose periodic and non-periodic functions into orthogonal frequency harmonics; apply Parseval's identity and the Convolution Theorem.",
             ["Compute Fourier series and transforms", "Use the Convolution Theorem to turn convolution into spectral multiplication"],
             "Why does a sharper pulse in time require a broader spectrum in frequency?",
             [("br_m_int_calc", "hard", "Fourier coefficients are inner-product integrals"),
              ("br_m_taylor", "hard", "Uses complex exponentials e^(i*omega*t)"),
              ("br_m_linalg_svd", "hard", "Interprets Fourier modes as an orthonormal basis")]),

        node("br_m_pde", "Mathematics", "Differential Equations", "Partial Differential Equations: Wave, Heat & Laplace", 19, 21, "college_upper", "CONCEPTUAL", "art5_harmonics",
             "Solve canonical linear PDEs (Heat, Wave, Laplace/Poisson) via separation of variables, eigenfunction expansions, and Green's functions.",
             ["Separate variables with boundary conditions", "Distinguish hyperbolic (wave), parabolic (diffusion), and elliptic (equilibrium) PDEs"],
             "Why does the Heat equation smooth sharp corners instantly while the Wave equation propagates them?",
             [("br_m_ode", "hard", "Separation reduces PDEs to coupled ODEs"),
              ("br_m_fourier", "hard", "Boundary-value modes form orthogonal Fourier/Sturm-Liouville bases"),
              ("br_m_vec_calc", "hard", "Uses the Laplacian operator")]),

        node("br_m_prob_theory", "Mathematics", "Probability & Statistics", "Probability Theory, Random Variables & Limit Theorems", 18, 20, "college_lower", "CONCEPTUAL", "art3_arithmetic",
             "Formalize probability spaces, conditional expectation, discrete/continuous distributions, variance, covariance, Law of Large Numbers, and CLT.",
             ["Compute expectations, variances, and marginals for joint distributions", "Apply Law of Large Numbers and Central Limit Theorem"],
             "Explain the difference between zero covariance and statistical independence with a concrete counterexample.",
             [("br_m_comb", "hard", "Discrete distributions build on combinatorics"),
              ("br_m_int_calc", "hard", "Continuous densities require integration"),
              ("mt_8atyuvPUZc", "soft", "Formalizes scatter correlation")]),

        node("br_m_bayes_info", "Mathematics", "Probability & Statistics", "Bayesian Inference & Information Theory (Entropy, KL)", 19, 21, "college_upper", "CONCEPTUAL", "art1_logic",
             "Update beliefs via Bayes' theorem; quantify uncertainty and compression via Shannon entropy, cross-entropy, KL divergence, and mutual information.",
             ["Compute posterior distributions and MAP/MLE estimates", "Prove Gibbs' inequality D_KL(P || Q) >= 0 and relate cross-entropy to log-likelihood"],
             "Why is minimizing cross-entropy loss mathematically identical to minimizing KL divergence to the true data distribution?",
             [("br_m_prob_theory", "hard", "Requires expectations over distributions"),
              ("br_m_exp_log", "hard", "Information is logarithmic in probability")]),

        node("br_m_complex_anal", "Mathematics", "Analysis", "Complex Analysis, Cauchy's Theorem & Residue Calculus", 19, 21, "college_upper", "CONCEPTUAL", "art4_geometry",
             "Analyze holomorphic functions via Cauchy-Riemann equations, contour integrals, Laurent series, and residue evaluation of real integrals.",
             ["Verify analyticity via Cauchy-Riemann", "Evaluate real improper integrals using the Residue Theorem"],
             "Why does a holomorphic function's integral around a closed loop depend only on enclosed poles?",
             [("br_m_quad_comp", "hard", "Extends complex arithmetic to calculus"),
              ("br_m_vec_calc", "hard", "Cauchy's theorem generalizes Green's theorem"),
              ("br_m_taylor", "hard", "Extends power series to Laurent expansions")]),

        node("br_m_var_calc", "Mathematics", "Analysis", "Calculus of Variations & Euler-Lagrange Equations", 19, 21, "college_upper", "CONCEPTUAL", "art4_geometry",
             "Find stationary functions of functionals J[y] = integral L(y, y', t) dt via first variation, Euler-Lagrange equations, and constraints.",
             ["Derive the Euler-Lagrange equation from delta J = 0", "Solve shortest-path and brachistochrone problems"],
             "Derive the Euler-Lagrange equation using integration by parts with fixed endpoints.",
             [("br_m_multivar_diff", "hard", "Uses partial derivatives of L wrt y and y'"),
              ("br_m_ode", "hard", "Euler-Lagrange produces differential equations")]),

        node("br_m_real_anal", "Mathematics", "Analysis", "Real Analysis, Metric Spaces & Convergence", 19, 21, "college_upper", "CONCEPTUAL", "art1_logic",
             "Build rigorous foundations of R: completeness, epsilon-delta proofs, compactness, uniform convergence, and Banach fixed-point contraction.",
             ["Prove Cauchy completeness and uniform vs pointwise convergence", "Apply the Banach Contraction Mapping Theorem"],
             "Why does a contraction mapping on a complete metric space guarantee a unique globally attracting fixed point?",
             [("br_m_limits", "hard", "Formalizes limits via epsilon-delta"),
              ("br_m_sets_rel", "hard", "Uses set-theoretic topology and cardinality")]),

        node("br_m_group_lie", "Mathematics", "Abstract Algebra", "Group Theory, Representations & Lie Algebras", 20, 22, "college_upper", "CONCEPTUAL", "art4_geometry",
             "Formalize symmetry via finite and continuous (Lie) groups, homomorphisms, irreducible representations, generators, and commutation relations.",
             ["Classify symmetries via groups (SO(3), SU(2), U(1))", "Connect Lie group generators to commutation algebras [J_i, J_j]"],
             "Why is SU(2) a double cover of SO(3), and what does that mean for spin-1/2 particles?",
             [("br_m_linalg_eig", "hard", "Representations map group elements to linear operators"),
              ("br_m_sets_rel", "hard", "Uses equivalence classes and quotient structures")]),

        node("br_m_diff_geom", "Mathematics", "Differential Geometry", "Manifolds, Metrics, Tensors & Curvature", 20, 22, "college_upper", "CONCEPTUAL", "art4_geometry",
             "Generalize Euclidean calculus to curved spaces via smooth manifolds, covariant/contravariant tensors, Christoffel symbols, geodesics, and Riemann curvature.",
             ["Transform covariant vs contravariant tensor components", "Interpret parallel transport holonomy as intrinsic curvature"],
             "Why does parallel-transporting a vector around a closed triangle on a sphere rotate it, whereas on a cylinder it does not?",
             [("br_m_vec_calc", "hard", "Generalizes multivariable geometry to manifolds"),
              ("br_m_linalg_maps", "hard", "Tensors are multilinear maps"),
              ("br_m_var_calc", "hard", "Geodesics extremize proper length/time")]),

        # =====================================================================
        # 3. HIGH SCHOOL PHYSICS (Ages 14-18) — Bridging from Marble Science
        # =====================================================================
        node("br_p_kinematics", "Physics", "Classical Mechanics", "1D & 2D Kinematics and Projectile Motion", 14, 16, "high_school", "PROCEDURAL", "art4_geometry",
             "Relate position, velocity, and acceleration as vector time-derivatives/integrals; analyze projectile and uniform circular motion.",
             ["Solve 2D projectile trajectories via independent axes", "Connect v = dx/dt and a = dv/dt to motion graphs"],
             "Show that for ideal projectile motion on level ground, range is maximized at 45 degrees.",
             [("mt_q-1a86ydgU", "hard", "Extends speed/distance-time graphs to vector acceleration"),
              ("br_m_vec_2d3d", "hard", "Decomposes 2D motion into orthogonal vectors")]),

        node("br_p_newton", "Physics", "Classical Mechanics", "Newtonian Dynamics & Free-Body Diagrams", 14, 16, "high_school", "CONCEPTUAL", "art4_geometry",
             "Apply F = ma in inertial frames with friction, tension, normal, and centripetal forces using free-body decomposition.",
             ["Construct accurate free-body diagrams on inclines and pulleys", "Distinguish action-reaction pairs from balanced forces on one body"],
             "A block slides down a rough incline at angle theta; derive its acceleration in terms of g, theta, and mu_k.",
             [("mt_tXxxCFl32J", "hard", "Formalizes Newton's 1st & 2nd Laws quantitatively"),
              ("mt_fbYbe3YSVj", "hard", "Applies Newton's 3rd Law to coupled systems"),
              ("br_p_kinematics", "hard", "Connects net force to acceleration")]),

        node("br_p_energy", "Physics", "Classical Mechanics", "Work, Conservative Forces & Energy Conservation", 14, 17, "high_school", "CONCEPTUAL", "art4_geometry",
             "Relate line-integral work to kinetic energy (Work-Energy Theorem), define potential energy for conservative forces, and conserve total mechanical energy.",
             ["Identify conservative vs dissipative forces", "Use energy conservation to bypass explicit force-time integration"],
             "Why does a block sliding down a frictionless curved track reach the same speed at height 0 regardless of track shape?",
             [("mt_w3_workdone", "hard", "Generalizes W = Fd to variable vector forces"),
              ("br_p_newton", "hard", "Work-energy derives from F = ma"),
              ("br_m_int_calc", "soft", "Formalizes W = integral F . dx")]),

        node("br_p_momentum", "Physics", "Classical Mechanics", "Linear Momentum, Impulse & Collisions", 15, 17, "high_school", "CONCEPTUAL", "art4_geometry",
             "Conserve total linear momentum in isolated systems; distinguish elastic vs inelastic collisions and center-of-mass motion.",
             ["Solve 1D/2D elastic and inelastic collision problems", "Relate impulse J = integral F dt to delta p"],
             "Why is momentum conserved in an inelastic collision even though kinetic energy is not?",
             [("br_p_newton", "hard", "Follows directly from Newton's 2nd and 3rd Laws"),
              ("br_p_energy", "hard", "Elastic collisions conserve both p and K")]),

        node("br_p_rotation", "Physics", "Classical Mechanics", "Rotational Dynamics, Moment of Inertia & Angular Momentum", 15, 18, "high_school", "CONCEPTUAL", "art4_geometry",
             "Analyze torque tau = r x F, moment of inertia I, rolling without slipping, and conservation of angular momentum L = r x p = I omega.",
             ["Compare rolling speeds of hoops vs solid spheres", "Apply angular momentum conservation when I changes"],
             "Why does a solid sphere beat a hollow hoop of the same mass and radius down an incline?",
             [("mt_vuNjYx3qOy", "hard", "Generalizes turning moments to rigid-body dynamics"),
              ("br_p_momentum", "hard", "Rotational analog of linear momentum"),
              ("br_p_energy", "hard", "Includes rotational kinetic energy 1/2 I omega^2")]),

        node("br_p_shm_waves", "Physics", "Waves & Oscillations", "Simple Harmonic Motion, Standing Waves & Resonance", 15, 18, "high_school", "CONCEPTUAL", "art5_harmonics",
             "Solve Hooke's law oscillations and small-angle pendulums; analyze wave superposition, standing-wave harmonics, beats, and Doppler shift.",
             ["Derive omega = sqrt(k/m) and period independence of amplitude", "Predict harmonic frequencies on strings and pipes"],
             "Explain resonance and why a guitar string supports only discrete standing-wave frequencies.",
             [("mt_w5HzPpOUmj", "hard", "Formalizes wave propagation quantitatively"),
              ("br_p_energy", "hard", "SHM trades kinetic and potential energy cyclically"),
              ("br_m_trig_unit", "hard", "Oscillations are sinusoidal in time")]),

        node("br_p_grav_orbits", "Physics", "Classical Mechanics", "Newtonian Gravitation & Kepler's Laws", 15, 18, "high_school", "CONCEPTUAL", "art6_cosmology",
             "Apply Newton's inverse-square law F = GmM/r^2, gravitational potential energy, escape velocity, and Kepler's three laws of planetary motion.",
             ["Derive circular orbital velocity and Kepler's 3rd Law", "Explain Kepler's 2nd Law via angular momentum conservation"],
             "Derive escape velocity from Earth using energy conservation and explain why Kepler's equal-areas law is angular momentum conservation.",
             [("mt_1nl396BaVa", "hard", "Formalizes orbital mechanics mathematically"),
              ("br_p_rotation", "hard", "Angular momentum conservation yields Kepler's 2nd Law"),
              ("br_m_conics_polar", "soft", "Orbits are conic sections")]),

        node("br_p_electrostatics", "Physics", "Electromagnetism", "Electrostatics, Coulomb's Law, Fields & Potential", 15, 18, "high_school", "CONCEPTUAL", "art4_geometry",
             "Compute electric fields E and scalar potentials V from discrete and symmetric charge distributions, capacitance, and field energy.",
             ["Apply superposition and Gauss's Law intuition to symmetric fields", "Relate E = -grad V and work q*delta V"],
             "Why is the electric field zero inside a conductor in electrostatic equilibrium?",
             [("mt_2_YoprauaJ", "hard", "Formalizes static charge interactions"),
              ("br_p_energy", "hard", "Electric potential is potential energy per unit charge"),
              ("br_m_vec_2d3d", "hard", "E is a 3D vector field")]),

        node("br_p_circuits", "Physics", "Electromagnetism", "DC/RC Circuits & Kirchhoff's Laws", 15, 18, "high_school", "PROCEDURAL", "art4_geometry",
             "Analyze multi-loop resistive and RC circuits via Kirchhoff's current (charge conservation) and voltage (energy conservation) rules.",
             ["Solve multi-loop networks with Kirchhoff's rules", "Derive exponential charging/discharging in an RC circuit"],
             "Show how Kirchhoff's loop and junction rules are consequences of energy and charge conservation.",
             [("mt_H3ZDK0EYNV", "hard", "Builds on Ohm's Law"),
              ("mt_loEMaQ8kFA", "hard", "Extends series/parallel circuits"),
              ("br_p_electrostatics", "hard", "Uses electric potential and capacitance"),
              ("br_m_exp_log", "soft", "RC transient decays as e^(-t/RC)")]),

        node("br_p_magnetism", "Physics", "Electromagnetism", "Magnetism, Lorentz Force & Electromagnetic Induction", 16, 18, "high_school", "CONCEPTUAL", "art4_geometry",
             "Analyze magnetic force F = q(v x B), Ampere's Law intuition, Faraday's Law of induction, and Lenz's Law.",
             ["Predict circular cyclotron trajectories from F = qv x B", "Apply Faraday's and Lenz's laws to changing magnetic flux"],
             "Why can a static magnetic field never do work on a free point charge, yet an electric generator produces energy?",
             [("mt__7BVYUN180", "hard", "Formalizes motor effect via cross product"),
              ("mt_2qkn8Lhc8e", "hard", "Links current to magnetic fields"),
              ("br_p_electrostatics", "hard", "Unifies E and B via Lorentz force"),
              ("br_m_vec_2d3d", "hard", "Requires 3D cross products")]),

        node("br_p_optics", "Physics", "Waves & Optics", "Geometric & Wave Optics: Interference & Diffraction", 16, 18, "high_school", "CONCEPTUAL", "art5_harmonics",
             "Analyze Snell's Law, thin lenses, Young's double-slit interference, diffraction gratings, and polarization of light.",
             ["Predict bright/dark fringe spacing d sin(theta) = m lambda", "Explain when ray optics breaks down into wave diffraction"],
             "What happens to a double-slit interference pattern when you halve the slit separation d?",
             [("mt_PifbJOuXrG", "hard", "Formalizes reflection and refraction via Snell's Law"),
              ("mt_FVERuBoCD1", "hard", "Quantifies ray diagrams"),
              ("mt_XSp-S0wter", "hard", "Treats light as an EM wave"),
              ("br_p_shm_waves", "hard", "Uses phase difference and superposition")]),

        node("br_p_thermo_hs", "Physics", "Thermodynamics", "Ideal Gas, Kinetic Theory & Laws of Thermodynamics", 16, 18, "high_school", "CONCEPTUAL", "art6_cosmology",
             "Connect microscopic molecular kinetic energy to temperature; apply PV = nRT, the First Law (dU = Q - W), Carnot efficiency, and Second Law entropy.",
             ["Calculate work and heat on PV diagrams", "State the First and Second Laws and Carnot's efficiency bound"],
             "Why can no heat engine operating between T_hot and T_cold exceed efficiency 1 - T_cold/T_hot?",
             [("mt_DI1cyAyGyN", "hard", "Extends calorimetry Q = mc delta T"),
              ("mt_i80I-1MLP2", "soft", "Connects microscopic thermal motion"),
              ("br_p_energy", "hard", "First Law is energy conservation including heat")]),

        node("br_p_modern_intro", "Physics", "Modern Physics", "Intro Special Relativity & Quantum Photoelectric Effect", 16, 18, "high_school", "CONCEPTUAL", "art6_cosmology",
             "Introduce constancy of c, time dilation, length contraction, E = mc^2, photon quantization E = hf, and de Broglie matter waves.",
             ["Compute Lorentz factor gamma and time dilation", "Explain why the photoelectric effect requires quantized photons E = hf"],
             "Why does increasing light intensity below the threshold frequency eject zero electrons, contradicting classical wave theory?",
             [("br_p_optics", "hard", "Contrasts wave vs photon behavior"),
              ("br_p_energy", "hard", "Applies energy conservation to photons and mass-energy"),
              ("br_m_diff_calc", "soft", "Supports relativistic kinematics")]),

        # =====================================================================
        # 4. COLLEGE PHYSICS MAJOR (Ages 18-22)
        # =====================================================================
        node("br_p_lagrangian", "Physics", "Analytical Mechanics", "Lagrangian Mechanics & Principle of Stationary Action", 19, 20, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Reformulate classical mechanics in generalized coordinates via L = T - V and Hamilton's principle delta S = 0, eliminating constraint forces.",
             ["Write Lagrangians in non-Cartesian coordinates (double pendulum, bead on wire)", "Derive equations of motion from Euler-Lagrange"],
             "Why is the Lagrangian formulation superior to F = ma for constrained systems in curvilinear coordinates?",
             [("br_p_newton", "hard", "Reformulates Newtonian dynamics"),
              ("br_p_energy", "hard", "Constructs L = T - V"),
              ("br_m_var_calc", "hard", "Applies Euler-Lagrange to the action functional")]),

        node("br_p_noether", "Physics", "Analytical Mechanics", "Noether's Theorem: Continuous Symmetries & Conservation", 19, 21, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Prove that every continuous differentiable symmetry of the action yields a conserved quantity (time->energy, space->momentum, rotation->angular momentum).",
             ["Identify cyclic coordinates and conjugate momenta", "Derive energy, momentum, and angular momentum conservation from symmetries"],
             "Use Noether's theorem to show why rotational invariance of L implies conservation of angular momentum.",
             [("br_p_lagrangian", "hard", "Operates directly on action invariance"),
              ("br_p_rotation", "soft", "Unifies linear and angular conservation laws")]),

        node("br_p_hamiltonian", "Physics", "Analytical Mechanics", "Hamiltonian Mechanics, Phase Space & Liouville's Theorem", 19, 21, "college_upper", "CONCEPTUAL", "art4_geometry",
             "Perform Legendre transforms from (q, q_dot) to phase space (q, p), derive Hamilton's equations, Poisson brackets, and Liouville volume conservation.",
             ["Transform L(q, q_dot) to H(q, p) and write Hamilton's equations", "Interpret Poisson brackets and phase-space incompressibility"],
             "Explain Liouville's theorem and how Poisson brackets foreshadow quantum commutators.",
             [("br_p_lagrangian", "hard", "Legendre transform of L"),
              ("br_m_ode", "hard", "Hamilton's equations are a 2n-dimensional flow")]),

        node("br_p_normal_modes", "Physics", "Analytical Mechanics", "Coupled Oscillators, Normal Modes & Continuum Limit", 19, 20, "college_lower", "REPRESENTATIONAL", "art5_harmonics",
             "Diagonalize coupled quadratic Lagrangians into independent normal modes and take the continuum limit to derive the 1D wave equation.",
             ["Solve generalized eigenvalue problems det(K - omega^2 M) = 0", "Take the discrete-to-continuum limit of a bead chain"],
             "How does diagonalizing the stiffness matrix decompose arbitrary coupled motion into independent harmonics?",
             [("br_p_lagrangian", "hard", "Small oscillations expand L to quadratic order"),
              ("br_p_shm_waves", "hard", "Generalizes single-body SHM"),
              ("br_m_linalg_eig", "hard", "Normal modes are eigenvectors")]),

        node("br_p_chaos", "Physics", "Analytical Mechanics", "Nonlinear Dynamics, Attractors & Deterministic Chaos", 20, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Analyze bifurcations, limit cycles, Lyapunov exponents, strange attractors, and sensitive dependence on initial conditions.",
             ["Distinguish fixed points, limit cycles, and strange attractors", "Explain positive Lyapunov exponents and predictability horizons"],
             "Why can a 2D continuous autonomous system never exhibit chaos (Poincare-Bendixson), while 3D systems like Lorenz can?",
             [("br_p_hamiltonian", "hard", "Compares conservative vs dissipative phase-space flows"),
              ("br_m_ode", "hard", "Uses phase-plane linearization and bifurcations")]),

        node("br_p_maxwell", "Physics", "Electrodynamics", "Maxwell's Equations in Differential & Integral Form", 19, 20, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Unify electricity and magnetism via Maxwell's four equations including displacement current, continuity of charge, and scalar/vector potentials.",
             ["Convert between integral and differential Maxwell equations", "Explain why Maxwell added displacement current to Ampere's Law"],
             "Show how taking the divergence of Ampere-Maxwell recovers local charge conservation.",
             [("br_p_electrostatics", "hard", "Provides Gauss's Law for E"),
              ("br_p_magnetism", "hard", "Provides Faraday and Ampere Laws"),
              ("br_m_vec_calc", "hard", "Requires div, curl, Stokes, and Gauss theorems")]),

        node("br_p_em_bvp", "Physics", "Electrodynamics", "Electrostatic Boundary Value Problems & Multipoles", 19, 21, "college_upper", "PROCEDURAL", "art4_geometry",
             "Solve Laplace's and Poisson's equations via uniqueness, method of images, separation of variables (spherical harmonics), and multipole expansion.",
             ["Apply uniqueness theorem and method of images", "Expand far-field potentials into monopole, dipole, and quadrupole terms"],
             "Why does the uniqueness theorem justify guessing a solution via image charges?",
             [("br_p_maxwell", "hard", "Electrostatics reduces Maxwell to Poisson/Laplace"),
              ("br_m_pde", "hard", "Solves elliptic PDEs with boundary conditions")]),

        node("br_p_em_waves", "Physics", "Electrodynamics", "Electromagnetic Waves, Poynting Flux & Radiation", 19, 21, "college_upper", "CONCEPTUAL", "art5_harmonics",
             "Derive the vacuum EM wave equation c = 1/sqrt(mu_0 eps_0), Poynting energy flux S = (E x B)/mu_0, Fresnel reflection, and dipole radiation.",
             ["Derive transverse EM waves from Maxwell's equations", "Compute radiated power and Larmor scaling for accelerating charges"],
             "Why must a charge accelerate to radiate electromagnetic energy to infinity?",
             [("br_p_maxwell", "hard", "Taking curl of Faraday + Ampere yields the wave equation"),
              ("br_p_optics", "hard", "Connects physical optics to Maxwell waves"),
              ("br_m_pde", "hard", "Applies wave equation and retarded potentials")]),

        node("br_p_sr_covariant", "Physics", "Relativity", "Special Relativity: Minkowski Spacetime & Four-Vectors", 19, 21, "college_lower", "REPRESENTATIONAL", "art6_cosmology",
             "Formulate Lorentz transformations as pseudo-orthogonal rotations preserving ds^2 = -c^2 dt^2 + dx^2, four-momentum, and covariant F^(mu nu) electrodynamics.",
             ["Compute invariant intervals and relativistic collision kinematics", "Show E and B unify into the antisymmetric field tensor F^(mu nu)"],
             "Why is E^2 - (pc)^2 = (mc^2)^2 an invariant across all inertial frames?",
             [("br_p_modern_intro", "hard", "Formalizes elementary time dilation/length contraction"),
              ("br_p_maxwell", "hard", "Maxwell's equations are Lorentz covariant"),
              ("br_m_linalg_maps", "hard", "Lorentz boosts are linear transformations preserving eta")]),

        node("br_p_qm_hilbert", "Physics", "Quantum Mechanics", "Quantum Mechanics Foundations: Hilbert Space & Dirac Notation", 19, 21, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Postulate quantum states as rays in complex Hilbert space, observables as Hermitian operators, Born probabilities, and Heisenberg uncertainty.",
             ["Manipulate kets/bras, commutators [A, B], and expectation values", "Derive Robertson-Schrodinger uncertainty from Cauchy-Schwarz"],
             "Why must physical observables be Hermitian operators, and what does [A, B] != 0 mean physically?",
             [("br_p_modern_intro", "hard", "Formalizes wave-particle duality and quantization"),
              ("br_m_linalg_eig", "hard", "Measurement outcomes are eigenvalues of Hermitian operators"),
              ("br_m_prob_theory", "hard", "Born rule gives probability distributions")]),

        node("br_p_qm_schrod", "Physics", "Quantum Mechanics", "Schrodinger Equation, Wells, Tunneling & Harmonic Oscillator", 19, 21, "college_lower", "PROCEDURAL", "art5_harmonics",
             "Solve 1D stationary/time-dependent Schrodinger equations for infinite/finite wells, barrier tunneling, and algebraic ladder operators a, a^dagger.",
             ["Solve energy eigenstates and transmission probability through a barrier", "Derive E_n = hbar omega (n + 1/2) via ladder operators"],
             "Why does a quantum harmonic oscillator have non-zero zero-point energy (1/2) hbar omega?",
             [("br_p_qm_hilbert", "hard", "Applies quantum postulates in position/energy bases"),
              ("br_p_hamiltonian", "hard", "Promotes classical H(q,p) to an operator"),
              ("br_m_pde", "hard", "Separates time-dependent Schrodinger PDE"),
              ("br_m_fourier", "hard", "Position and momentum wavefunctions are Fourier duals")]),

        node("br_p_qm_spin_h", "Physics", "Quantum Mechanics", "Angular Momentum, Spin-1/2 & the Hydrogen Atom", 20, 21, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Derive quantized angular momentum from [L_i, L_j] = i hbar eps_ijk L_k, Pauli spin matrices, addition of angular momentum, and exact Hydrogen orbitals.",
             ["Compute spin-1/2 Stern-Gerlach probabilities with Pauli matrices", "Explain Hydrogen degeneracy (n, l, m) and periodic-table shell structure"],
             "Why can you simultaneously measure L^2 and L_z, but not L_x and L_z?",
             [("br_p_qm_schrod", "hard", "Extends Schrodinger equation to 3D central potentials"),
              ("br_m_group_lie", "soft", "Angular momentum generators form su(2)"),
              ("mt_Z_Wu_77ybI", "soft", "Explains atomic structure from first principles")]),

        node("br_p_qm_approx", "Physics", "Quantum Mechanics", "Perturbation Theory, Variational Principle & Scattering", 20, 22, "college_upper", "PROCEDURAL", "art4_geometry",
             "Compute energy shifts and transitions for non-solvable Hamiltonians via time-independent/dependent perturbation theory, Fermi's Golden Rule, and variational bounds.",
             ["Apply 1st/2nd-order perturbation theory and variational upper bounds", "Use Fermi's Golden Rule to estimate transition rates"],
             "Prove that for any trial state |psi>, <psi|H|psi>/<psi|psi> >= E_0.",
             [("br_p_qm_spin_h", "hard", "Applies approximations to realistic atoms and Zeeman/Stark shifts"),
              ("br_m_complex_anal", "soft", "Green's functions and contour poles appear in scattering")]),

        node("br_p_qm_entangle", "Physics", "Quantum Mechanics", "Identical Particles, Entanglement & Bell Inequalities", 20, 22, "college_upper", "CONCEPTUAL", "art1_logic",
             "Derive boson/fermion exchange symmetry (Pauli Exclusion), tensor-product entangled states, density matrices, decoherence, and violation of Bell's inequality.",
             ["Distinguish product states from entangled states via reduced density matrices", "Explain why Bell's inequality rules out local hidden-variable theories"],
             "Why does the antisymmetry of a two-fermion wavefunction immediately enforce the Pauli Exclusion Principle?",
             [("br_p_qm_spin_h", "hard", "Builds on spin-1/2 singlet/triplet states"),
              ("br_m_bayes_info", "soft", "Connects von Neumann entropy and entanglement")]),

        node("br_p_statmech_ens", "Physics", "Statistical Mechanics", "Statistical Ensembles, Partition Functions & Boltzmann Entropy", 20, 21, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Derive thermodynamics from microstate counting: S = k_B ln Omega, microcanonical/canonical/grand canonical ensembles, and Z = sum e^(-beta E_i).",
             ["Extract average energy, heat capacity, and free energy from ln Z", "Connect Shannon entropy to Boltzmann/Gibbs thermodynamic entropy"],
             "Show how <E> = -d(ln Z)/d(beta) and why the canonical distribution maximizes entropy for fixed mean energy.",
             [("br_p_thermo_hs", "hard", "Derives macroscopic thermodynamics microscopically"),
              ("br_p_hamiltonian", "hard", "Phase space volume defines microstates"),
              ("br_m_bayes_info", "hard", "Maximum-entropy principle yields the Boltzmann factor")]),

        node("br_p_statmech_q", "Physics", "Statistical Mechanics", "Quantum Statistics (Fermi-Dirac / Bose-Einstein) & Phase Transitions", 20, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Derive Fermi-Dirac and Bose-Einstein occupancy, Fermi energy, Bose-Einstein condensation, Ising ferromagnetism, critical exponents, and renormalization intuition.",
             ["Contrast Boltzmann, Fermi-Dirac, and Bose-Einstein distributions", "Explain spontaneous symmetry breaking in the 2D Ising model"],
             "Why does electron degeneracy pressure hold up white dwarf stars even at zero temperature?",
             [("br_p_statmech_ens", "hard", "Uses grand canonical partition function"),
              ("br_p_qm_entangle", "hard", "Exchange symmetry distinguishes fermions from bosons")]),

        node("br_p_gr", "Physics", "Relativity", "General Relativity: Equivalence Principle & Einstein Field Equations", 20, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Connect gravity to spacetime curvature via the Equivalence Principle, geodesic motion, Einstein Field Equations G_(mu nu) = 8 pi G T_(mu nu), and Schwarzschild black holes.",
             ["Explain gravitational redshift and light bending via Equivalence Principle", "Interpret Schwarzschild horizon and gravitational time dilation"],
             "Explain John Wheeler's summary: 'Spacetime tells matter how to move; matter tells spacetime how to curve.'",
             [("br_p_sr_covariant", "hard", "Locally reduces to Minkowski spacetime"),
              ("br_p_grav_orbits", "hard", "Reduces to Newtonian gravity in the weak-field limit"),
              ("br_m_diff_geom", "hard", "Formulated in Riemann/Ricci curvature tensors")]),

        node("br_p_cond_matter", "Physics", "Condensed Matter", "Solid State Physics: Bloch's Theorem, Band Structure & Semiconductors", 20, 22, "college_upper", "CONCEPTUAL", "art5_harmonics",
             "Analyze periodic crystal lattices, reciprocal space, Bloch waves, electronic band gaps separating metals/insulators/semiconductors, and p-n junctions.",
             ["Explain band gaps via Bragg reflection at Brillouin zone boundaries", "Distinguish metals, semiconductors, and insulators by Fermi level"],
             "How does a periodic atomic potential produce allowed energy bands and forbidden band gaps?",
             [("br_p_qm_approx", "hard", "Nearly-free electron and tight-binding approximations"),
              ("br_p_statmech_q", "hard", "Fermi-Dirac statistics fills bands"),
              ("br_m_fourier", "hard", "Reciprocal lattice is the 3D Fourier dual of the crystal")]),

        node("br_p_particle", "Physics", "Particle & Nuclear Physics", "Gauge Symmetry, Feynman Diagrams & the Standard Model", 21, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Understand local gauge invariance (U(1)xSU(2)xSU(3)), quarks/leptons/bosons, relativistic QFT intuition, Feynman rules, and conservation laws.",
             ["Explain how local phase invariance demands a gauge field (photon)", "Read tree-level QED Feynman diagrams and check conservation laws"],
             "Why does demanding local U(1) phase invariance of the Dirac/Schrodinger field force the existence of electromagnetism?",
             [("br_p_qm_approx", "hard", "Perturbative transition amplitudes generalize to Feynman diagrams"),
              ("br_p_sr_covariant", "hard", "Combines quantum mechanics with special relativity"),
              ("br_p_noether", "hard", "Symmetries govern conserved charges"),
              ("br_m_group_lie", "hard", "Gauge forces correspond to Lie groups")]),

        node("br_p_cosmo", "Physics", "Astrophysics & Cosmology", "Astrophysics & Cosmology: Stars, Friedmann Equations & CMB", 20, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Apply gravity, nuclear physics, and GR to stellar hydrostatic equilibrium, expanding FLRW spacetime, Hubble law, Cosmic Microwave Background, and dark matter/energy.",
             ["Interpret the Friedmann equation for matter, radiation, and Lambda domination", "Explain observational evidence for dark matter and the CMB"],
             "Why does radiation energy density dilute as a^(-4) while matter dilutes as a^(-3) in an expanding universe?",
             [("mt_lHasFmgvnT", "soft", "Formalizes stellar evolution quantitatively"),
              ("mt_v9uYnIY5-B", "soft", "Formalizes cosmic large-scale structure"),
              ("br_p_gr", "hard", "FLRW metric solves Einstein's equations"),
              ("br_p_statmech_q", "hard", "CMB is a near-perfect blackbody photon gas")]),

        # =====================================================================
        # 5. HIGH SCHOOL & COLLEGE COMPUTER SCIENCE MAJOR (Ages 14-22)
        # =====================================================================
        node("br_cs_bin_fp", "Computing", "Computer Systems", "Binary, Two's Complement & IEEE-754 Floating Point", 14, 17, "high_school", "REPRESENTATIONAL", "art3_arithmetic",
             "Represent signed integers (two's complement) and real numbers (IEEE-754 FP32/BF16/FP16) in bits; analyze overflow, precision, and rounding error.",
             ["Convert signed integers to two's complement", "Explain why BF16 trades mantissa precision for FP32's 8-bit exponent range"],
             "Why does 0.1 + 0.2 != 0.3 in IEEE-754 binary floating point, and how does BF16 differ from FP16?",
             [("mt_WQiVj8gIRs", "hard", "Extends binary on/off bits to numeric encodings"),
              ("br_m_exp_rad", "hard", "Floating point uses base-2 scientific exponents")]),

        node("br_cs_bool_gates", "Computing", "Computer Architecture", "Boolean Algebra, Logic Gates & Digital Circuits", 14, 17, "high_school", "CONCEPTUAL", "art1_logic",
             "Apply Boolean algebra (De Morgan's laws, Karnaugh/SOP simplification) to build adders, multiplexers, latches, and flip-flops from NAND/NOR gates.",
             ["Simplify Boolean expressions using De Morgan's laws", "Build a 1-bit full adder and distinguish combinational vs sequential logic"],
             "Show how NAND alone is functionally complete by constructing NOT, AND, and OR from NAND gates.",
             [("mt_WQiVj8gIRs", "hard", "Operates on binary 0/1 values"),
              ("br_m_disc_logic", "soft", "Isomorphic to propositional logic")]),

        node("br_cs_prog_struct", "Computing", "Programming", "Functions, Scope, Abstraction & Testing", 14, 16, "high_school", "PROCEDURAL", "art1_logic",
             "Decompose problems into composable functions with clear preconditions, lexical scope, pure vs stateful behavior, and unit tests.",
             ["Refactor monolithic code into clean functions with invariants", "Write unit tests covering edge cases"],
             "What is the difference between a pure function and one with side effects, and why does that help debugging?",
             [("mt_YZOjP8KHsM", "hard", "Builds on program variables"),
              ("mt_JTuhd-cPiV", "hard", "Builds on nested loops and control flow"),
              ("mt_5UtPmgdoQ9", "hard", "Formalizes systematic testing and debugging")]),

        node("br_cs_recursion", "Computing", "Algorithms", "Recursion, Call Stacks & Recurrence Relations", 15, 18, "high_school", "CONCEPTUAL", "art1_logic",
             "Design recursive algorithms with base cases and structural reduction; trace stack frames and connect recursion directly to mathematical induction.",
             ["Trace recursion trees and stack memory depth", "Prove correctness of recursive functions via induction"],
             "Why does naive recursive Fibonacci take O(2^n) time, and what happens to the call stack without a base case?",
             [("br_cs_prog_struct", "hard", "Requires function calls and local scope"),
              ("br_m_seq_ind", "hard", "Recursion is the computational mirror of induction")]),

        node("br_cs_lin_ds", "Computing", "Data Structures", "Arrays, Linked Lists, Stacks, Queues & Hash Tables", 16, 19, "high_school", "REPRESENTATIONAL", "art1_logic",
             "Compare contiguous arrays, dynamic arrays, linked lists, LIFO stacks, FIFO queues, and hash tables with collision resolution.",
             ["Analyze cache locality and insert/lookup/delete tradeoffs", "Explain hash table O(1) expected lookup and resizing"],
             "Why are contiguous arrays often faster in practice than linked lists even when both are O(n) traversal?",
             [("br_cs_prog_struct", "hard", "Implements structured data abstractions"),
              ("br_m_prob_theory", "soft", "Expected O(1) hashing relies on uniform distribution")]),

        node("br_cs_bigo", "Computing", "Algorithms", "Asymptotic Complexity (Big-O, Theta, Omega) & Master Theorem", 17, 19, "college_lower", "CONCEPTUAL", "art3_arithmetic",
             "Prove asymptotic upper/lower/tight time and space bounds; solve divide-and-conquer recurrences via recursion trees and the Master Theorem.",
             ["Rank growth rates (1, log n, n, n log n, n^2, 2^n)", "Apply the Master Theorem to T(n) = a T(n/b) + f(n)"],
             "Use the Master Theorem to compare T(n) = 2T(n/2) + n against T(n) = 4T(n/2) + n.",
             [("br_cs_recursion", "hard", "Analyzes recursive work"),
              ("br_m_exp_log", "hard", "Uses logarithmic and exponential growth rates"),
              ("br_m_limits", "soft", "Formalizes asymptotic ratios as n -> infinity")]),

        node("br_cs_sort_search", "Computing", "Algorithms", "Sorting, Binary Search & Comparison Lower Bounds", 17, 19, "college_lower", "PROCEDURAL", "art1_logic",
             "Implement binary search, mergesort, quicksort, and radix/counting sort; prove the Omega(n log n) comparison-sorting lower bound.",
             ["Prove binary search invariant and O(log n) bound", "Prove Omega(n log n) via decision tree height log2(n!)"],
             "Why can radix sort run in O(n) time without violating the Omega(n log n) comparison sorting lower bound?",
             [("br_cs_lin_ds", "hard", "Operates on arrays and partitions"),
              ("br_cs_bigo", "hard", "Proves tight complexity bounds"),
              ("br_m_comb", "hard", "Decision tree has n! leaves")]),

        node("br_cs_trees_heaps", "Computing", "Data Structures", "Binary Trees, Balanced BSTs (AVL/RB) & Priority Queues", 18, 20, "college_lower", "REPRESENTATIONAL", "art1_logic",
             "Maintain O(log n) ordered dynamic sets via balanced search trees (rotations/invariants), binary heaps, tries, and B-trees.",
             ["Maintain heap invariant during sift-up/sift-down", "Explain how rotations prevent O(n) BST degeneration"],
             "When should you pick a balanced BST over a hash table, and why is a heap O(n) to build bottom-up?",
             [("br_cs_lin_ds", "hard", "Extends linear structures to hierarchical ones"),
              ("br_cs_recursion", "hard", "Tree traversals are structurally recursive"),
              ("br_cs_bigo", "hard", "Guarantees worst-case O(log n) height")]),

        node("br_cs_graph_alg", "Computing", "Algorithms", "Graph Algorithms: BFS/DFS, Dijkstra, MST & Max-Flow", 18, 20, "college_lower", "PROCEDURAL", "art4_geometry",
             "Traverse and optimize graphs via BFS, DFS, topological sort, strongly connected components, Dijkstra/Bellman-Ford, Kruskal/Prim MST, and Max-Flow/Min-Cut.",
             ["Implement topological sort (Kahn/DFS) and detect cycles", "Explain why Dijkstra fails with negative edge weights"],
             "Why does Kahn's algorithm guarantee a valid prerequisite ordering for any finite DAG, and detect cycles if any exist?",
             [("br_m_graph_theory", "hard", "Provides formal graph/DAG/cut theorems"),
              ("br_cs_trees_heaps", "hard", "Dijkstra and Prim require priority queues"),
              ("br_cs_bigo", "hard", "Analyzes O((V+E) log V) runtimes")]),

        node("br_cs_dp_greedy", "Computing", "Algorithms", "Divide & Conquer, Greedy Choice & Dynamic Programming", 18, 20, "college_lower", "CONCEPTUAL", "art1_logic",
             "Identify optimal substructure and overlapping subproblems; design memoized/tabulated DP algorithms and prove greedy exchange arguments.",
             ["Formulate DP state, transitions, and base cases", "Distinguish when greedy works (exchange proof) vs fails (needs DP)"],
             "Give an example where greedy coin change fails and show how dynamic programming solves it cleanly.",
             [("br_cs_recursion", "hard", "DP memoizes overlapping recursive subproblems"),
              ("br_cs_bigo", "hard", "Turns exponential recursion into polynomial time"),
              ("br_cs_graph_alg", "soft", "DP is shortest/longest path on a subproblem DAG")]),

        node("br_cs_rand_amort", "Computing", "Algorithms", "Amortized Analysis, Randomized & Approximation Algorithms", 19, 21, "college_upper", "CONCEPTUAL", "art3_arithmetic",
             "Prove amortized bounds (potential method for dynamic arrays, union-find), analyze randomized quicksort/hashing, and design polynomial-time approximations.",
             ["Use potential functions for amortized O(1) operations", "Analyze expected runtime via linearity of expectation"],
             "Explain how the potential method proves dynamic-array doubling is O(1) amortized despite O(n) resizes.",
             [("br_cs_dp_greedy", "hard", "Builds on core algorithm design"),
              ("br_m_prob_theory", "hard", "Randomized analysis relies on expectation and tail bounds")]),

        node("br_cs_arch_pipe", "Computing", "Computer Architecture", "CPU Datapath, ISA, Pipelining & Branch Prediction", 18, 20, "college_lower", "CONCEPTUAL", "art1_logic",
             "Trace instructions from ISA through fetch/decode/execute/memory/writeback pipelines; resolve structural, data (forwarding), and control hazards.",
             ["Identify RAW/WAR/WAW hazards and forwarding paths", "Explain why speculative branch prediction multiplies IPC"],
             "Why can a 5-stage pipeline execute nearly 1 instruction per cycle even though each instruction takes 5 cycles?",
             [("br_cs_bool_gates", "hard", "Datapaths and ALUs are built from logic gates and flip-flops"),
              ("br_cs_bin_fp", "hard", "ISA executes binary/floating-point encodings")]),

        node("br_cs_mem_cache", "Computing", "Computer Architecture", "Memory Hierarchy, Caches, Virtual Memory & Coherence", 19, 21, "college_lower", "CONCEPTUAL", "art1_logic",
             "Exploit temporal/spatial locality across L1/L2/L3 caches, TLBs, multi-level page tables, cache-coherence protocols (MESI), and roof-line bandwidth limits.",
             ["Predict cache miss behavior from matrix traversal order", "Trace virtual-to-physical translation through TLB and page tables"],
             "Why can transposing an inner loop speed up a C/CUDA program by 10x without changing a single FLOP?",
             [("br_cs_arch_pipe", "hard", "Memory latency stalls the CPU pipeline"),
              ("br_cs_lin_ds", "soft", "Explains array vs linked-list locality")]),

        node("br_cs_gpu_arch", "Computing", "Computer Architecture", "SIMD/SIMT Parallelism, GPU Warps & Tensor Core Execution", 19, 22, "college_upper", "CONCEPTUAL", "art4_geometry",
             "Understand GPU SMs, 32-thread SIMT warps, coalesced HBM access, shared-memory bank conflicts, arithmetic intensity (Roofline), and Tensor Core matrix tiles.",
             ["Compute arithmetic intensity (FLOPs/byte) to diagnose memory vs compute bottlenecks", "Explain why tiling GEMMs into shared memory/Tensor Cores gives 10x+ speedups"],
             "Why did moving Braid's attention from scalar SIMT cores to cuBLAS BF16 Tensor Cores speed up A100 training by 3.5x?",
             [("br_cs_mem_cache", "hard", "Extends cache/roofline reasoning to HBM + SRAM"),
              ("br_cs_bin_fp", "hard", "Uses BF16/FP8 mixed-precision accumulation"),
              ("br_m_linalg_maps", "hard", "Core workload is tiled matrix multiplication")]),

        node("br_cs_os_conc", "Computing", "Operating Systems", "Processes, Threads, Scheduling, Concurrency & Deadlock", 19, 21, "college_lower", "CONCEPTUAL", "art1_logic",
             "Manage OS kernel isolation, system calls, preemptive scheduling, mutexes, condition variables, atomic CAS, race conditions, and deadlock prevention.",
             ["Identify the four Coffman conditions for deadlock", "Synchronize producer-consumer threads without data races"],
             "What are the four necessary conditions for deadlock, and how does lock ordering break circular wait?",
             [("br_cs_mem_cache", "hard", "Processes rely on virtual memory and hardware atomics"),
              ("mt_XXpEz9tyu6", "soft", "Formalizes concurrent execution")]),

        node("br_cs_automata", "Computing", "Theory of Computation", "Finite Automata, Regular Languages & Context-Free Grammars", 19, 21, "college_lower", "CONCEPTUAL", "art0_grammar",
             "Prove DFA/NFA/regex equivalence, apply the Pumping Lemma, and parse hierarchical syntax using Context-Free Grammars and pushdown automata.",
             ["Convert NFA to DFA via subset construction", "Use the Pumping Lemma to prove a^n b^n is not regular"],
             "Why can a finite automaton never match arbitrarily nested parentheses, whereas a CFG with a stack can?",
             [("br_m_sets_rel", "hard", "Languages are sets of strings over Sigma*"),
              ("br_m_graph_theory", "hard", "Automata are labeled state-transition graphs"),
              ("mt_T9IXrlxfx2", "soft", "Formalizes grammatical clause recursion")]),

        node("br_cs_turing_np", "Computing", "Theory of Computation", "Turing Machines, Undecidability & NP-Completeness", 19, 21, "college_upper", "CONCEPTUAL", "art1_logic",
             "Define Turing computability, prove the Halting Problem undecidable by diagonalization, classify P vs NP, and construct polynomial-time reductions (SAT).",
             ["Prove the Halting Problem is undecidable", "Reduce 3-SAT to CLIQUE or VERTEX-COVER to show NP-completeness"],
             "Explain why proving P = NP would mean every efficiently verifiable problem is also efficiently solvable.",
             [("br_cs_automata", "hard", "Turing machines generalize finite/pushdown automata"),
              ("br_cs_dp_greedy", "hard", "Contrasts polynomial algorithms against intractable search"),
              ("br_m_disc_logic", "hard", "SAT is Boolean formula satisfiability")]),

        node("br_cs_pl_types", "Computing", "Programming Languages", "Lambda Calculus, Functional Abstraction & Type Systems", 19, 21, "college_upper", "CONCEPTUAL", "art0_grammar",
             "Formalize computation via untyped/typed lambda calculus, closures, algebraic data types, parametric polymorphism, and type safety (progress + preservation).",
             ["Reduce lambda expressions and represent closures", "Explain how static type soundness prevents runtime type errors"],
             "What do 'progress' and 'preservation' guarantee together about a well-typed program?",
             [("br_cs_recursion", "hard", "Generalizes higher-order functions and recursion"),
              ("br_m_disc_logic", "hard", "Curry-Howard links types to logical propositions")]),

        node("br_cs_compilers", "Computing", "Compilers", "Compilers: Parsing, SSA IR, Optimization & Code Generation", 20, 22, "college_upper", "PROCEDURAL", "art0_grammar",
             "Translate source languages through lexing, AST parsing, type checking, Static Single Assignment (SSA) IR, dataflow optimizations, and graph-coloring register allocation.",
             ["Construct CFG/SSA form and perform dead-code elimination", "Model register allocation as graph coloring"],
             "Why does SSA form dramatically simplify compiler optimizations like constant propagation and dead-code elimination?",
             [("br_cs_automata", "hard", "Lexers use regex/DFA; parsers use CFGs"),
              ("br_cs_pl_types", "hard", "Semantic analysis performs type checking"),
              ("br_cs_arch_pipe", "hard", "Backend emits target ISA instructions"),
              ("br_cs_graph_alg", "hard", "CFG dominance and register interference are graph problems")]),

        node("br_cs_networks", "Computing", "Networking", "Computer Networks: TCP/IP, Routing & Congestion Control", 19, 21, "college_lower", "CONCEPTUAL", "art1_logic",
             "Understand layered packet switching (Ethernet/IP/TCP/HTTP), BGP/OSPF routing, reliable delivery, sliding-window flow control, and AIMD congestion control.",
             ["Trace an HTTP request across DNS, TCP handshake, IP routing, and ACK", "Explain why TCP uses additive-increase multiplicative-decrease"],
             "How does TCP achieve reliable ordered delivery over an unreliable best-effort IP network?",
             [("mt_Hft-0nxZvB", "hard", "Formalizes network architecture"),
              ("mt_el7qeUK-Cd", "hard", "Formalizes packet routing"),
              ("br_cs_graph_alg", "soft", "Shortest-path routing runs on network graphs")]),

        node("br_cs_distributed", "Computing", "Distributed Systems", "Distributed Systems: Clocks, Consensus (Raft/Paxos) & CAP", 20, 22, "college_upper", "CONCEPTUAL", "art1_logic",
             "Reason about partial failure, network partitions, Lamport/vector clocks, linearizability, CAP tradeoff, and fault-tolerant replicated state machines (Raft/Paxos).",
             ["Explain why wall-clock timestamps cannot order distributed events", "Trace leader election and log replication quorum safety in Raft"],
             "During a network partition, why must a replicated system choose between linearizable consistency and availability?",
             [("br_cs_networks", "hard", "Operates over asynchronous fallible networks"),
              ("br_cs_os_conc", "hard", "Extends concurrency across separate failure domains")]),

        node("br_cs_databases", "Computing", "Databases", "Database Internals: Relational Algebra, B-Trees, LSM & ACID/MVCC", 19, 21, "college_upper", "CONCEPTUAL", "art1_logic",
             "Design normalized schemas, optimize relational queries, store indexed pages in B+-trees or LSM-trees, and enforce ACID transactions via WAL and MVCC.",
             ["Compare read/write amplification of B+-trees vs LSM-trees", "Explain how Write-Ahead Logging guarantees durability across crashes"],
             "How does MVCC let readers scan consistent snapshots without blocking concurrent writers?",
             [("br_cs_trees_heaps", "hard", "Storage engines build on disk-friendly B-trees"),
              ("br_cs_os_conc", "hard", "Transaction isolation requires concurrency control"),
              ("br_m_sets_rel", "hard", "Relational algebra is founded on set theory")]),

        node("br_cs_crypto", "Computing", "Security & Cryptography", "Modern Cryptography: Hashes, Symmetric/Public-Key & ZK", 20, 22, "college_upper", "CONCEPTUAL", "art3_arithmetic",
             "Construct confidentiality and integrity from cryptographic hashes, AES/AEAD, Diffie-Hellman, RSA/ECC public-key schemes, digital signatures, and zero-knowledge proofs.",
             ["Distinguish encryption, MACs, and digital signatures", "Explain how modular exponentiation enables Diffie-Hellman key exchange"],
             "Why does RSA security depend on factoring being hard while modular exponentiation is fast?",
             [("br_m_num_theory", "hard", "RSA/DH rely directly on modular arithmetic and Euler's theorem"),
              ("br_cs_turing_np", "soft", "Security rests on computational hardness assumptions"),
              ("br_m_prob_theory", "hard", "Semantic security is probabilistic")]),

        node("br_cs_ml_opt", "Computing", "Machine Learning", "Optimization, Gradient Descent & Generalization Theory", 19, 21, "college_lower", "CONCEPTUAL", "art4_geometry",
             "Fit predictive models by minimizing empirical risk via SGD/AdamW/Muon; analyze convexity, bias-variance tradeoff, regularization, and train/val generalization.",
             ["Derive gradients for linear and logistic regression", "Diagnose underfitting vs overfitting from train/val curves"],
             "Why does L2 weight decay correspond mathematically to a Gaussian prior in MAP estimation?",
             [("br_m_multivar_diff", "hard", "Gradient descent follows -grad L"),
              ("br_m_linalg_svd", "hard", "Conditioning and least-squares geometry govern convergence"),
              ("br_m_bayes_info", "hard", "Cross-entropy and MAP connect ML to probability"),
              ("mt_ofOGCQ7FWj", "soft", "Formalizes pattern classification")]),

        node("br_cs_autodiff_nn", "Computing", "Machine Learning", "Backpropagation, Automatic Differentiation & Deep Networks", 19, 21, "college_lower", "PROCEDURAL", "art4_geometry",
             "Compute exact vector-Jacobian products via reverse-mode autodiff; train deep MLPs/CNNs/ResNets using normalization, residual skips, and proper init scaling.",
             ["Trace forward activations and backward VJP gradients through a residual block", "Explain why residual connections and RMSNorm prevent vanishing/exploding gradients"],
             "Why is reverse-mode autodiff O(1) passes for scalar loss wrt millions of parameters, whereas forward-mode is O(P)?",
             [("br_cs_ml_opt", "hard", "Provides loss functions and optimizers"),
              ("br_cs_graph_alg", "hard", "Backprop traverses the computation DAG in reverse topological order"),
              ("br_cs_gpu_arch", "soft", "Executed on GPU Tensor Cores")]),

        node("br_cs_transformers", "Computing", "Machine Learning", "Self-Attention, Transformers, Recurrence & Scaling Laws", 20, 22, "college_upper", "CONCEPTUAL", "art5_harmonics",
             "Build causal self-attention, RoPE positional geometry, GQA, SwiGLU, looped/recurrent depth (Toroid), FlashAttention tiling, and Chinchilla/uP scaling laws.",
             ["Derive scaled dot-product attention and causal masking", "Analyze compute-optimal parameter/token scaling and recurrent depth tradeoffs"],
             "Why do we divide QK^T by sqrt(d_k) before softmax, and how does looped depth decouple effective depth from parameter count?",
             [("br_cs_autodiff_nn", "hard", "Transformers are deep residual neural networks"),
              ("br_cs_gpu_arch", "hard", "FlashAttention and batched GEMMs map to Tensor Cores"),
              ("br_m_fourier", "soft", "RoPE encodes relative position via multi-frequency rotations")]),

        node("br_cs_rl_gen", "Computing", "Machine Learning", "Reinforcement Learning (MDPs) & Deep Generative Models", 20, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Optimize sequential decision policies via Bellman equations, Q-learning, and policy gradients; model complex data distributions via autoregressive, VAE, and diffusion/flow models.",
             ["Write the Bellman optimality equation for an MDP", "Connect score matching / flow matching to stochastic differential equations"],
             "Compare credit assignment in next-token cross-entropy vs sparse-reward reinforcement learning.",
             [("br_cs_autodiff_nn", "hard", "Uses neural function approximators"),
              ("br_m_prob_theory", "hard", "MDPs and generative models are stochastic processes"),
              ("br_cs_dp_greedy", "hard", "Value iteration is dynamic programming on state space")]),

        node("br_cs_interp_platonic", "Computing", "Machine Learning", "Representation Geometry, Mechanistic Interpretability & Curricula", 21, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Probe neural representations via linear probes, CKA similarity, effective rank (RankMe), circuits, phantom gradients, and developmental curriculum geometry.",
             ["Compute CKA between model representations across architectures/scales", "Explain why coarse-to-fine curricula prevent premature geometric crystallization"],
             "What does the Platonic Representation Hypothesis predict about CKA alignment as models scale, and how can curriculum order accelerate it?",
             [("br_cs_transformers", "hard", "Studies internal circuits of transformer models"),
              ("br_m_linalg_svd", "hard", "CKA and RankMe are spectral Gram-matrix metrics"),
              ("br_m_real_anal", "soft", "Fixed-point contraction explains drift-free looped depth")]),

        # =====================================================================
        # 6. RHETORIC, SCIENTIFIC EPISTEMOLOGY & CORE WRITING (Ages 14-22)
        # =====================================================================
        node("br_r_logic_fallacies", "English", "Rhetoric & Logic", "Argument Structure, Syllogisms & Informal Fallacies", 14, 17, "high_school", "CONCEPTUAL", "art1_logic",
             "Deconstruct prose arguments into premises and conclusions; spot strawman, equivocation, post-hoc, base-rate neglect, and hidden assumptions.",
             ["Map implicit premises in real essays", "Distinguish valid deductive form from empirical soundness"],
             "Identify the logical flaw in confusing P(A|B) with P(B|A) in a medical or legal argument.",
             [("mt_gMSFymQlrW", "hard", "Extends evaluating non-fiction arguments"),
              ("mt_dmFnJzxKwz", "hard", "Tests whether evidence actually supports the claim")]),

        node("br_r_rhetoric_style", "English", "Rhetoric & Composition", "Analytical Essay Writing, Rhetoric & Clear Exposition", 15, 18, "high_school", "LANGUAGE", "art2_rhetoric",
             "Synthesize complex claims with counterarguments, clear transitions, precise definitions, and calibrated epistemic confidence.",
             ["Structure a thesis-driven essay addressing strongest counterarguments", "Edit dense prose for clarity and logical flow"],
             "Rewrite a vague paragraph into crisp claim-evidence-warrant prose without losing nuance.",
             [("mt_Qxyikkkzam", "hard", "Elevates persuasive writing to rigorous synthesis"),
              ("mt_hjtbA3g-Nn", "hard", "Scales paragraph cohesion to full essays"),
              ("br_r_logic_fallacies", "hard", "Ensures rhetorical arguments are logically sound")]),

        node("br_r_exp_design", "Science", "Scientific Method", "Experimental Design, Controls, Confounds & Error Analysis", 15, 19, "high_school", "CONCEPTUAL", "art1_logic",
             "Design zero-confound A/B experiments, propagate measurement uncertainty, compute confidence intervals, and avoid p-hacking or data leakage.",
             ["Isolate independent variables and match marginal confounds", "Propagate uncertainty through formulas and distinguish statistical vs practical significance"],
             "Why must an A/B curriculum experiment match the integrated token marginal across arms before comparing ordering effects?",
             [("mt_ArVBEpMAPk", "hard", "Formalizes controlling variables"),
              ("br_m_prob_theory", "hard", "Requires variance, sampling error, and hypothesis testing")]),

        node("br_r_causal_inf", "Science", "Scientific Method", "Causal Inference vs Correlation & Counterfactuals", 19, 22, "college_upper", "CONCEPTUAL", "art1_logic",
             "Distinguish observational correlation from causal intervention using DAGs, confounders, colliders, Simpson's paradox, and ablation controls.",
             ["Draw causal DAGs to identify confounders vs mediators", "Explain why twin/sham controls isolate mechanism from parameter count"],
             "Give an example of Simpson's paradox and explain how controlling for a collider can create spurious correlation.",
             [("br_r_exp_design", "hard", "Extends randomized experiments to structural causality"),
              ("br_m_graph_theory", "hard", "Causal models are directed acyclic graphs"),
              ("br_m_bayes_info", "soft", "Connects conditional probability to do-calculus")]),

        node("br_r_num_methods", "Computing", "Scientific Computing", "Numerical Methods, Simulation & Stability Analysis", 19, 21, "college_lower", "PROCEDURAL", "art3_arithmetic",
             "Solve ODEs, PDEs, roots, and linear systems numerically (RK4, conjugate gradient, FFT, Monte Carlo); analyze truncation, roundoff, and CFL stability.",
             ["Compare Euler vs RK4 truncation error and stiffness", "Diagnose numerical instability and finite-precision drift"],
             "Why does explicit Euler blow up on stiff ODEs unless step size dt is tiny, and how do contractive/implicit steps stabilize it?",
             [("br_m_ode", "hard", "Discretizes differential equations"),
              ("br_cs_bin_fp", "hard", "Accounts for floating-point roundoff"),
              ("br_m_linalg_svd", "hard", "Condition numbers govern numerical linear algebra")]),

        node("br_r_tech_writing", "English", "Technical Communication", "Scientific & Technical Paper Writing", 19, 22, "college_upper", "LANGUAGE", "art2_rhetoric",
             "Communicate original research cleanly: falsifiable hypotheses, reproducible methods, honest negative/limitation reporting, and clear quantitative figures.",
             ["Draft an IMRaD paper section with reproducible claims", "Separate hardware-measured facts from projections"],
             "What distinguishes a falsifiable scientific claim from hype in a machine learning paper?",
             [("br_r_rhetoric_style", "hard", "Applies structured exposition to technical domains"),
              ("br_r_exp_design", "hard", "Requires rigorous methodology and error bars"),
              ("mt_Qcsl1Z1x0l", "hard", "Requires accurate citation and source evaluation")]),

        node("br_r_phil_sci", "Science", "Epistemology", "Philosophy of Science, Modeling & Effective Theories", 19, 22, "college_upper", "CONCEPTUAL", "art6_cosmology",
             "Analyze falsifiability, Occam's razor, effective theories across scales (Newton -> GR, Thermo -> StatMech), and the limits of formal models.",
             ["Explain how a newer theory subsumes an older effective theory as a limiting case", "Articulate the map-vs-territory distinction in modeling"],
             "Why is Newtonian mechanics still 'true' as an effective theory even after Relativity and Quantum Mechanics?",
             [("br_r_exp_design", "hard", "Grounds epistemology in empirical testability"),
              ("br_p_gr", "soft", "Illustrates limiting correspondence to Newtonian gravity"),
              ("br_p_statmech_ens", "soft", "Illustrates micro-to-macro emergence")]),
    ]
    topics = [t for t, _ in specs]
    deps = [e for _, es in specs for e in es]
    return topics, deps


def map_upstream_art(t: dict) -> str:
    s = (t.get("subject") or "").lower()
    d = (t.get("domain") or "").lower()
    if s in ("english", "français"):
        return "art0_grammar" if any(k in d for k in ("phon", "spell", "gramm", "vocab", "read", "word", "print", "letter")) else "art2_rhetoric"
    if s == "computing" or s == "learning to learn":
        return "art1_logic"
    if s in ("history", "geography", "personal & social development", "life skills"):
        return "art2_rhetoric"
    if s == "mathematics":
        if any(k in d for k in ("geom", "shape", "measure", "angle", "space", "coord")):
            return "art4_geometry"
        return "art3_arithmetic"
    if s in ("art & design", "performing arts"):
        return "art5_harmonics"
    if s == "science":
        if any(k in d for k in ("wave", "sound", "light")):
            return "art5_harmonics"
        if any(k in d for k in ("force", "motion", "energy")):
            return "art4_geometry"
        return "art6_cosmology"
    return "art2_rhetoric"


def main():
    up_topics = json.load(open(UPSTREAM_TOPICS, "r", encoding="utf-8"))
    up_deps = json.load(open(UPSTREAM_DEPS, "r", encoding="utf-8"))
    if isinstance(up_topics, dict):
        up_topics = up_topics.get("topics", list(up_topics.values()))
    if isinstance(up_deps, dict):
        up_deps = up_deps.get("dependencies", list(up_deps.values()))

    for t in up_topics:
        t["source"] = "marble_os_taxonomy"
        age_e = t.get("ageRangeEnd") or 10
        t["tier"] = "elementary" if age_e <= 11 else "middle_school"
        t["liberal_art"] = map_upstream_art(t)

    ext_topics, ext_deps = build_extension()

    all_topics = up_topics + ext_topics
    all_deps = up_deps + ext_deps

    by_id: Dict[str, dict] = {}
    for t in all_topics:
        assert t["id"] not in by_id, f"Duplicate node ID: {t['id']}"
        by_id[t["id"]] = t

    # Validate every edge exists & deduplicate
    children: Dict[str, List[str]] = collections.defaultdict(list)
    parents: Dict[str, List[str]] = collections.defaultdict(list)
    seen_edges = set()
    clean_deps = []
    for e in all_deps:
        u = e["prerequisiteId"]
        v = e["topicId"]
        assert u in by_id, f"Missing prerequisiteId {u} (for {v})"
        assert v in by_id, f"Missing topicId {v}"
        assert u != v, f"Self loop on {u}"
        if (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        clean_deps.append(e)
        children[u].append(v)
        parents[v].append(u)

    # Kahn topological sort + exact DAG depth (longest path from roots!)
    indeg = {nid: len(parents[nid]) for nid in by_id}
    depth = {nid: 0 for nid in by_id}
    q = collections.deque(sorted(nid for nid, d in indeg.items() if d == 0))
    topo: List[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in children[u]:
            if depth[u] + 1 > depth[v]:
                depth[v] = depth[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    assert len(topo) == len(by_id), f"CYCLE DETECTED! Only sorted {len(topo)}/{len(by_id)} nodes!"

    # Verify ZERO orphan extension nodes (every HS/college node must connect back to Marble K-8!)
    ext_orphans = [t["id"] for t in ext_topics if depth[t["id"]] == 0]
    assert not ext_orphans, f"Orphan extension nodes found: {ext_orphans}"

    # Compute exact transitive downstream dependents for unified centrality!
    descendants: Dict[str, set] = {}
    for u in reversed(topo):
        ds = set()
        for v in children[u]:
            ds.add(v)
            ds.update(descendants[v])
        descendants[u] = ds

    max_desc = max(len(s) for s in descendants.values()) or 1
    max_depth = max(depth.values())

    for nid, t in by_id.items():
        t["depth"] = depth[nid]
        t["direct_prereqs"] = len(parents[nid])
        t["direct_dependents"] = len(children[nid])
        t["transitive_dependents"] = len(descendants[nid])
        t["unified_centrality"] = round(len(descendants[nid]) / float(max_desc), 4)

    # Summarize developmental waves
    waves = collections.defaultdict(list)
    for nid in topo:
        waves[depth[nid]].append(nid)

    tier_counts = collections.Counter(t["tier"] for t in all_topics)
    subj_counts = collections.Counter(t["subject"] for t in all_topics)
    art_counts = collections.Counter(t["liberal_art"] for t in all_topics)

    os.makedirs(os.path.dirname(OUT_DAG), exist_ok=True)
    dag_payload = {
        "name": "Braid K-22 Physics & Computer Science Unified Prerequisite DAG",
        "version": "1.0",
        "stats": {
            "total_topics": len(all_topics),
            "upstream_marble_topics": len(up_topics),
            "braid_hs_college_topics": len(ext_topics),
            "total_edges": len(clean_deps),
            "upstream_edges": len(up_deps),
            "extension_edges": len(clean_deps) - len(up_deps),
            "max_depth": max_depth,
            "cycles": 0,
            "tiers": dict(tier_counts),
            "subjects": dict(subj_counts),
            "liberal_arts": dict(art_counts),
        },
        "topics": [by_id[nid] for nid in topo],
        "dependencies": clean_deps,
    }
    with open(OUT_DAG, "w", encoding="utf-8") as f:
        json.dump(dag_payload, f, indent=2)

    wave_summary = []
    for d in range(max_depth + 1):
        nids = waves[d]
        subjs = collections.Counter(by_id[n]["subject"] for n in nids)
        tiers = collections.Counter(by_id[n]["tier"] for n in nids)
        arts = collections.Counter(by_id[n]["liberal_art"] for n in nids)
        examples = [by_id[n]["name"] for n in sorted(nids, key=lambda x: -by_id[x]["transitive_dependents"])[:6]]
        wave_summary.append({
            "depth": d,
            "count": len(nids),
            "tiers": dict(tiers),
            "subjects": dict(subjs),
            "liberal_arts": dict(arts),
            "top_hub_examples": examples,
        })
    with open(OUT_WAVES, "w", encoding="utf-8") as f:
        json.dump({"max_depth": max_depth, "waves": wave_summary}, f, indent=2)

    print(f"\n=== BRAID K->22 PHYSICS + CS UNIFIED DAG BUILT & VERIFIED ===")
    print(f"  Nodes   : {len(all_topics)} ({len(up_topics)} Marble K-8 + {len(ext_topics)} Braid HS/College Physics+CS)")
    print(f"  Edges   : {len(clean_deps)} ({len(up_deps)} upstream + {len(clean_deps)-len(up_deps)} HS/College + bridge edges)")
    print(f"  Cycles  : 0 (100% valid DAG, 0 orphan college nodes!)")
    print(f"  Depth   : 0 .. {max_depth} ({max_depth + 1} developmental wavefronts)")
    print(f"  Tiers   : {dict(tier_counts)}")
    print(f"  Arts    : {dict(sorted(art_counts.items()))}")
    print("\nTop 10 Highest-Centrality Load-Bearing Hubs in K->College DAG:")
    for t in sorted(all_topics, key=lambda x: -x["transitive_dependents"])[:10]:
        print(f"  [d={t['depth']:2d} | {t['transitive_dependents']:4d} deps] {t['subject']:12s} | {t['name']} ({t['id']})")
    print("\nDeepest Capstone Physics & CS Frontier Nodes:")
    for t in sorted(ext_topics, key=lambda x: (-x["depth"], x["subject"]))[:12]:
        print(f"  [d={t['depth']:2d} | age {t['ageRangeStart']}-{t['ageRangeEnd']}] {t['subject']:11s} | {t['name']}")


if __name__ == "__main__":
    main()
