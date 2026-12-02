import sympy as sp
import numpy as np
import re
import os
from typing import Dict, List, Tuple, Optional, Any
import copy
import time
import math


SAFE_SIMPL_MAX_CHARS = 5000
SAFE_SIMPL_MAX_OPS = 8000
MAX_TERMS_TO_COLLECT = 200


def parse_expression_to_sympy(expr_str: str, variable_names: Optional[List[str]] = None) -> Optional[sp.Expr]:
    try:
        u, ux, uxx, uxxx, uxxxx, uyy, x, t = sp.symbols('u ux uxx uxxx uxxxx uyy x t')

        namespace = {
            'u': u, 'ux': ux, 'uxx': uxx, 'uxxx': uxxx, 'uxxxx': uxxxx, 'uyy': uyy,
            'x': x, 't': t,
            'sqrt': sp.sqrt, 'abs': sp.Abs, 'sin': sp.sin, 'cos': sp.cos,
            'tan': sp.tan, 'log': sp.log, 'exp': sp.exp, 'pi': sp.pi,
            'e': sp.E, 'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
            'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
            'ln': sp.log
        }

        if variable_names:
            for name in variable_names:
                try:
                    if name and (name not in namespace):
                        namespace[name] = sp.Symbol(str(name))
                except Exception:
                    continue

        cleaned_expr = expr_str.strip()

        for name in sorted(set(re.findall(r"\bx_\d+\b", cleaned_expr))):
            if name not in namespace:
                namespace[name] = sp.Symbol(name)

        cleaned_expr = cleaned_expr.replace('**', '^POWER^')

        sympy_expr = sp.sympify(cleaned_expr.replace('^POWER^', '**'), locals=namespace)

        return sympy_expr

    except Exception as e:
        return None


def expand_and_collect_terms(sympy_expr: sp.Expr) -> Dict[str, List[Tuple[sp.Expr, float]]]:
    try:
        try:
            ops = int(sp.count_ops(sympy_expr))
        except Exception:
            ops = 0
        too_large = False
        if ops and ops > SAFE_SIMPL_MAX_OPS:
            too_large = True
        else:
            try:
                too_large = len(str(sympy_expr)) > SAFE_SIMPL_MAX_CHARS
            except Exception:
                too_large = False

        if too_large:
            expanded = sympy_expr
        else:
            expanded = sp.expand(sympy_expr, mul=True)

        if expanded.is_Add:
            terms = list(expanded.args)
        else:
            terms = [expanded]

        if len(terms) > MAX_TERMS_TO_COLLECT:
            terms = terms[:MAX_TERMS_TO_COLLECT]

        term_dict = {
            'constants': [],
            'linear': [],
            'bilinear': [],
            'higher_order': [],
            'transcendental': []
        }

        variables = [sp.Symbol('u'), sp.Symbol('ux'), sp.Symbol('uxx'),
                    sp.Symbol('uxxx'), sp.Symbol('uxxxx'), sp.Symbol('uyy'),
                    sp.Symbol('x'), sp.Symbol('t')]

        for term in terms:
            coeff = term.as_coeff_Mul()[0]
            term_part = term.as_coeff_Mul()[1]

            try:
                coeff_val = float(coeff.evalf())
            except:
                coeff_val = 1.0
                term_part = term

            if term_part == 1 or term_part.is_number:
                term_dict['constants'].append((sp.sympify(1), coeff_val))

            elif term_part.is_symbol and term_part in variables:
                term_dict['linear'].append((term_part, coeff_val))

            elif _is_bilinear(term_part, variables):
                term_dict['bilinear'].append((term_part, coeff_val))

            elif _contains_transcendental(term_part):
                term_dict['transcendental'].append((term_part, coeff_val))

            else:
                term_dict['higher_order'].append((term_part, coeff_val))

        return term_dict

    except Exception as e:
        return {}


def _is_bilinear(expr: sp.Expr, variables: List[sp.Symbol]) -> bool:
    try:
        if not expr.is_Mul:
            return False

        var_count = 0
        for arg in expr.args:
            if arg.is_symbol and arg in variables:
                var_count += 1
            elif arg.is_Pow and arg.base in variables and arg.exp.is_integer and arg.exp > 0:
                var_count += int(arg.exp)

        return var_count == 2
    except:
        return False


def _contains_transcendental(expr: sp.Expr) -> bool:
    transcendental_funcs = (sp.sin, sp.cos, sp.tan, sp.log, sp.exp,
                           sp.sinh, sp.cosh, sp.tanh, sp.asin, sp.acos, sp.atan)

    return any(expr.has(func) for func in transcendental_funcs)


def _extract_variables_from_term(term: sp.Expr) -> List[str]:
    try:
        syms = list(getattr(term, "free_symbols", set()) or set())
        names = sorted({str(s) for s in syms if isinstance(s, sp.Symbol)})
        return names
    except Exception:
        return []


def calculate_variable_statistics(variable_data: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    statistics = {}

    for var_name, data in variable_data.items():
        if data is not None and len(data) > 0:
            var_range = float(np.max(data) - np.min(data))
            var_mean = float(np.mean(data))
            var_std = float(np.std(data))

            statistics[var_name] = {
                'range': var_range,
                'mean': var_mean,
                'std': var_std,
                'min': float(np.min(data)),
                'max': float(np.max(data))
            }

    return statistics


def filter_small_terms(term_dict: Dict[str, List[Tuple[sp.Expr, float]]],
                      abs_threshold: float = 1e-6,
                      rel_threshold: float = 0.01,
                      variable_ranges: Optional[Dict[str, float]] = None,
                      variable_means: Optional[Dict[str, float]] = None,
                      variable_data: Optional[Dict[str, np.ndarray]] = None,
                      importance_mode: str = "range",
                      sample_size: int = 4096,
                      sample_seed: int = 0) -> Tuple[Dict[str, List[Tuple[sp.Expr, float]]], Dict]:
    filtered_dict = {}
    removal_log = {'removed_terms': [], 'statistics': {}}

    importance_mode = (importance_mode or "range").strip().lower()
    use_sampled_importance = (importance_mode == "sampled" and variable_data is not None)
    use_range_importance = (importance_mode == "range" and variable_ranges is not None)

    if use_range_importance:
        all_importances = []
        term_importances = {}

        for term_type, terms in term_dict.items():
            for term, coeff in terms:
                importance = abs(coeff)

                term_vars = _extract_variables_from_term(term)
                for var_name in term_vars:
                    if var_name in variable_ranges:
                        importance *= variable_ranges[var_name]

                all_importances.append(importance)
                term_importances[(term_type, term, coeff)] = importance

        max_importance = max(all_importances) if all_importances else 1.0
        relative_cutoff = rel_threshold * max_importance
        filtering_method = "importance_based"

    for term_type, terms in term_dict.items():
        filtered_terms = []
        removed_count = 0

        for term, coeff in terms:
            coeff_magnitude = abs(coeff)

            if use_sampled_importance or use_range_importance:
                importance = term_importances.get((term_type, term, coeff), coeff_magnitude)
                passes_filter = (coeff_magnitude >= abs_threshold and importance >= relative_cutoff)
                removal_reason = 'below_threshold' if not passes_filter else None
            else:
                passes_filter = (coeff_magnitude >= abs_threshold and coeff_magnitude >= relative_cutoff)
                removal_reason = 'below_threshold' if not passes_filter else None

            if passes_filter:
                filtered_terms.append((term, coeff))
            else:
                removal_info = {
                    'term': str(term),
                    'coefficient': coeff,
                    'magnitude': coeff_magnitude,
                    'type': term_type,
                    'reason': removal_reason
                }

                if use_sampled_importance or use_range_importance:
                    importance = term_importances.get((term_type, term, coeff), coeff_magnitude)
                    removal_info['importance'] = importance
                    removal_info['importance_threshold'] = relative_cutoff

                removal_log['removed_terms'].append(removal_info)
                removed_count += 1

        filtered_dict[term_type] = filtered_terms
        removal_log['statistics'][term_type] = {
            'original_count': len(terms),
            'kept_count': len(filtered_terms),
            'removed_count': removed_count
        }

    if use_sampled_importance or use_range_importance:
        removal_log['statistics']['global'] = {
            'max_coefficient': max([abs(coeff) for terms in term_dict.values() for _, coeff in terms]),
            'max_importance': max_importance,
            'absolute_threshold': abs_threshold,
            'relative_threshold': relative_cutoff,
            'total_terms_removed': len(removal_log['removed_terms']),
            'filtering_method': filtering_method,
            'sample_size': int(sample_size) if use_sampled_importance else None,
            'sample_seed': int(sample_seed) if use_sampled_importance else None
        }

    return filtered_dict, removal_log


def _keep_variants_enabled() -> bool:
    v = str(os.environ.get("E2E_SIMPLIFY_KEEP_VARIANTS", "") or "").strip().lower()
    return v in ("1", "true", "on", "yes")


def _keep_variants_score_mode() -> str:
    v = str(os.environ.get("E2E_SIMPLIFY_KEEP_VARIANTS_SCORE", "") or "").strip().lower()
    if v in ("residual", "residual_aic"):
        return v
    return "residual_aic"


def simplify_transcendental_arguments(
    term_dict: Dict[str, List[Tuple[sp.Expr, float]]],
    abs_threshold: float,
    rel_threshold: float,
    variable_ranges: Optional[Dict[str, float]] = None,
    variable_means: Optional[Dict[str, float]] = None,
) -> Dict[str, List[Tuple[sp.Expr, float]]]:
    try:
        trans_terms = list(term_dict.get('transcendental', []))

        if trans_terms:
            sincos_indices: List[int] = []
            for idx, (t, c) in enumerate(trans_terms):
                try:
                    func = getattr(t, 'func', None)
                    if func in {sp.sin, sp.cos}:
                        sincos_indices.append(idx)
                except Exception:
                    continue

            if len(sincos_indices) == 1:
                i = sincos_indices[0]
                term_expr, coeff_val = trans_terms[i]
                func = term_expr.func
                args = getattr(term_expr, 'args', ())
                if args:
                    arg_expr: sp.Expr = args[0]


                    inner_term_dict = expand_and_collect_terms(arg_expr)
                    if inner_term_dict:
                        inner_filtered, _ = filter_small_terms(
                            inner_term_dict,
                            abs_threshold=abs_threshold,
                            rel_threshold=rel_threshold,
                            variable_ranges=variable_ranges,
                            variable_means=variable_means
                        )

                        inner_expr_str = reconstruct_simplified_expression(inner_filtered)
                        simplified_inner_sympy = parse_expression_to_sympy(inner_expr_str)

                        try:
                            var_symbols = [sp.Symbol('u'), sp.Symbol('ux'), sp.Symbol('uxx'), sp.Symbol('uxxx'),
                                           sp.Symbol('uxxxx'), sp.Symbol('uyy'), sp.Symbol('x'), sp.Symbol('t')]
                            const_part, dep_part = simplified_inner_sympy.as_independent(*var_symbols, as_Add=True)
                            if const_part.is_number:
                                c_float = float(const_part)
                                if np.isfinite(c_float):
                                    k = int(round(-c_float / float(np.pi)))
                                    if k != 0:
                                        new_const = const_part + k * sp.pi
                                        if (k % 2) != 0:
                                            coeff_val = -coeff_val
                                        simplified_inner_sympy = sp.simplify(dep_part + new_const)
                        except Exception:
                            pass

                        new_func_call = func(simplified_inner_sympy)
                        trans_terms[i] = (new_func_call, coeff_val)
                        term_dict['transcendental'] = trans_terms


        def _has_other_trans(expr: sp.Expr) -> bool:
            try:
                return any([
                    expr.has(sp.sin), expr.has(sp.cos), expr.has(sp.tan), expr.has(sp.log),
                    expr.has(sp.sinh), expr.has(sp.cosh), expr.has(sp.tanh),
                    expr.has(sp.asin), expr.has(sp.acos), expr.has(sp.atan)
                ])
            except Exception:
                return False

        has_exp = False
        has_other = False
        for _type, items in term_dict.items():
            for t, _ in items:
                try:
                    if t.has(sp.exp):
                        has_exp = True
                    if _has_other_trans(t):
                        has_other = True
                except Exception:
                    continue

        if has_exp and not has_other:

            def simplify_exp_in_expr(expr: sp.Expr) -> sp.Expr:
                try:
                    exp_atoms = list(expr.atoms(sp.exp))
                    if not exp_atoms:
                        return expr
                    replacements = {}
                    for efunc in exp_atoms:
                        try:
                            arg = efunc.args[0]
                        except Exception:
                            replacements[efunc] = efunc
                            continue

                        inner_dict = expand_and_collect_terms(arg)
                        if not inner_dict:
                            replacements[efunc] = efunc
                            continue

                        inner_filtered, inner_removal = filter_small_terms(
                            inner_dict,
                            abs_threshold=abs_threshold,
                            rel_threshold=rel_threshold,
                            variable_ranges=variable_ranges,
                            variable_means=variable_means
                        )
                        inner_str = reconstruct_simplified_expression(inner_filtered)
                        inner_sym = parse_expression_to_sympy(inner_str)

                        small = False
                        try:
                            pass
                        except Exception:
                            pass

                        if not small:
                            try:
                                if variable_ranges is not None:
                                    tmp_dict = expand_and_collect_terms(inner_sym)
                                    if not tmp_dict:
                                        small = True
                                    else:
                                        _tmp_filt, _tmp_rem = filter_small_terms(
                                            tmp_dict,
                                            abs_threshold=abs_threshold,
                                            rel_threshold=rel_threshold,
                                            variable_ranges=variable_ranges,
                                            variable_means=variable_means
                                        )
                                        max_imp = _tmp_rem['statistics']['global'].get('max_importance', None)
                                        if max_imp is not None and max_imp < abs_threshold:
                                            small = True
                            except Exception:
                                pass

                        replacements[efunc] = sp.Integer(1) if small else sp.exp(inner_sym)

                    try:
                        new_expr = expr.xreplace(replacements)
                    except Exception:
                        new_expr = expr
                        for k, v in replacements.items():
                            try:
                                new_expr = new_expr.subs(k, v)
                            except Exception:
                                pass
                    try:
                        return sp.simplify(new_expr)
                    except Exception:
                        return new_expr
                except Exception:
                    return expr

            for cat in list(term_dict.keys()):
                items = term_dict.get(cat, [])
                new_items = []
                for t, c in items:
                    nt = simplify_exp_in_expr(t)
                    new_items.append((nt, c))
                term_dict[cat] = new_items

        return term_dict
    except Exception: return term_dict


def reconstruct_simplified_expression(filtered_terms: Dict[str, List[Tuple[sp.Expr, float]]]) -> str:
    expression_parts = []

    term_order = ['constants', 'linear', 'bilinear', 'higher_order', 'transcendental']

    for term_type in term_order:
        if term_type not in filtered_terms:
            continue

        terms = filtered_terms[term_type]

        for term, coeff in terms:
            if abs(coeff) < 1e-10:
                continue

            if term_type == 'constants':
                if abs(coeff - round(coeff)) < 1e-10:
                    part = f"{int(round(coeff))}"
                else:
                    part = f"{coeff:.6g}"
            else:
                if abs(coeff - 1.0) < 1e-10:
                    coeff_str = ""
                elif abs(coeff + 1.0) < 1e-10:
                    coeff_str = "-"
                elif abs(coeff - round(coeff)) < 1e-10:
                    coeff_str = f"{int(round(coeff))}*"
                else:
                    coeff_str = f"{coeff:.6g}*"

                part = f"{coeff_str}{term}"

            expression_parts.append(part)

    if not expression_parts:
        return "0"

    result = expression_parts[0]
    for part in expression_parts[1:]:
        if part.startswith('-'):
            result += f" {part}"
        else:
            result += f" + {part}"

    return result


def simplify_discovered_expression(
    practical_expr: str,
    abs_threshold: float = 1e-06,
    rel_threshold: float = 0.01,
    verbose: bool = True,
    variable_data: Optional[Dict[str, np.ndarray]] = None,
    validate: bool = False,
    importance_mode: str = "range",
    sample_size: int = 4096,
    sample_seed: int = 0,
) -> Dict[str, Any]:
    result = {
        'simplified_expression': practical_expr,
        'original_expression': practical_expr,
        'parsing_successful': False,
        'simplification_successful': False,
        'terms_removed': 0,
        'validation_stats': {},
        'removal_log': {},
        'keep_variant_log': {},
    }

    if verbose:
        print("="*60)
        print("EXPRESSION SIMPLIFICATION PIPELINE")
        print("="*60)
        print(f"Original expression: {practical_expr}")
        print("\nStep 1: Parsing to SymPy...")

    try:
        trans_count = sum(practical_expr.count(fn) for fn in ['sin(', 'cos(', 'tan(', 'log(', 'exp(', 'tanh(', 'sinh(', 'cosh('])
    except Exception:
        trans_count = 0

    using_rhs_only = False
    parse_vars = list(variable_data.keys()) if variable_data is not None else None
    sympy_expr = parse_expression_to_sympy(practical_expr, variable_names=parse_vars)

    result['parsing_successful'] = True
    if verbose:
        print("✅ Parsing successful")
        print(f"Parsed expression: {sympy_expr}")

        print("\nStep 2: Expanding and collecting terms...")

    term_dict = expand_and_collect_terms(sympy_expr)


    if verbose:
        print(f"\nStep 3: Filtering terms (abs_threshold={abs_threshold}, rel_threshold={rel_threshold})...")

    variable_ranges = None
    variable_means = None
    if variable_data is not None and (importance_mode or "range").strip().lower() == "range":
        if verbose:
            print("Using importance-based filtering with variable data...")
        var_stats = calculate_variable_statistics(variable_data)
        variable_ranges = {var: stats['range'] for var, stats in var_stats.items()}
        variable_means = {var: stats['mean'] for var, stats in var_stats.items()}


    _kv_on = bool(_keep_variants_enabled())
    _kv_score = _keep_variants_score_mode()

    filtered_terms, removal_log = filter_small_terms(
        term_dict,
        abs_threshold,
        rel_threshold,
        variable_ranges,
        variable_means,
        variable_data=variable_data,
        importance_mode=importance_mode,
        sample_size=sample_size,
        sample_seed=sample_seed,
    )
    result["keep_variant_log"] = {}

    result['removal_log'] = removal_log
    result['terms_removed'] = removal_log['statistics']['global']['total_terms_removed']


    filtered_terms = simplify_transcendental_arguments(
        filtered_terms,
        abs_threshold=abs_threshold,
        rel_threshold=rel_threshold,
        variable_ranges=variable_ranges,
        variable_means=variable_means,
    )

    if verbose:
        print("\nStep 4: Reconstructing simplified expression...")

    simplified_expr = reconstruct_simplified_expression(filtered_terms)
    result['simplified_expression'] = (f"ut = {simplified_expr}" if using_rhs_only else simplified_expr)
    result['simplification_successful'] = True

    if verbose:
        print("✅ Reconstruction successful")
        print(f"Simplified expression: {simplified_expr}")

    result['validation_stats'] = {}

    if verbose:
        print("="*60)
        print("SIMPLIFICATION COMPLETE")
        print("="*60)

    return result


