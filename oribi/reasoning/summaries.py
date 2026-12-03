"""Aggregation of statistics already summarized at the source grain."""

from collections.abc import Mapping

from ..models.evidence import Evidence, Recommendation, SemanticContext
from ..profiling.observations import ColumnObservation


def _pooled_recommendation(
    statistic: str, evidence: tuple[Evidence, ...], spec: Mapping[str, object],
    column: ColumnObservation, observations: Mapping[str, ColumnObservation],
) -> Recommendation | None:
    # A column-level declaration covers the measure definition and units.
    # A partial set of summaries cannot establish a result for all groups.
    rows = len(column.series)
    if spec.get("comparable") is not True or column.finite_count != rows:
        return None
    if statistic in {"min", "max"}:
        bound, extrema = ("minimum", "minima") if statistic == "min" else ("maximum", "maxima")
        basis = Evidence("comparable_extrema",
                         "The source declares comparable extrema and every row has a finite value.",
                         {"summary_count": rows})
        return Recommendation(
            statistic.upper(), "recommended",
            f"The {bound} of comparable group {extrema} gives the {bound} across those groups.",
            (*evidence, basis),
        )
    if statistic != "mean":
        return None

    partition, count = spec.get("partition_by"), spec.get("count")
    if not isinstance(partition, str) or not isinstance(count, str):
        return None
    groups, weights = observations.get(partition), observations.get(count)
    if (
        len({column.name, partition, count}) != 3 or groups is None or weights is None
        or not groups.distinct_count_exact or groups.distinct_count != rows
        or not weights.positive_whole_counts
    ):
        return None
    basis = Evidence(
        "pooled_mean_inputs",
        "The source declares disjoint groups and their contributing counts. Each group "
        "occurs once with a finite mean and a positive whole count.",
        {"partition_by": partition, "count_column": count, "group_count": rows},
    )
    return Recommendation(
        "WEIGHTED MEAN", "recommended",
        f"Compute sum(mean × count) / sum(count) using the contributing counts in {count}. "
        "The result inherits any rounding in the group means.",
        (*evidence, basis),
    )


def summary_recommendations(
    semantic: SemanticContext, spec: Mapping[str, object], column: ColumnObservation,
    observations: Mapping[str, ColumnObservation],
) -> tuple[Recommendation, ...]:
    summary = next((e for e in semantic.evidence if e.code == "summary_statistic"), None)
    if summary is None:
        return ()
    statistic = summary.details["statistic"]
    evidence = semantic.evidence
    if statistic == "mean":
        interpretation = (
            "A simple mean weights each group equally. A pooled mean requires comparable "
            "measurements, disjoint groups and the contributing count for each mean."
        )
    elif statistic in {"median", "percentile"}:
        interpretation = (
            f"Averages and medians of group {statistic}s describe the groups. Recovering the pooled "
            f"{statistic} requires the underlying observations or their distributions."
        )
    else:
        interpretation = "Averages describe the reported group extrema. A pooled bound requires comparable extrema."

    pooled = (
        _pooled_recommendation(statistic, evidence, spec, column, observations)
        if summary.details["declared"] else None
    )
    recommendations = [
        Recommendation("SUM", "not_applicable", "Adding group summaries cannot recover an additive total.", evidence),
        Recommendation("MEAN", "caution", interpretation, evidence),
        Recommendation("MEDIAN", "useful", "The median describes the middle reported group summary.", evidence),
    ]
    for op in ("MIN", "MAX"):
        if pooled and pooled.operation == op:
            recommendations.append(pooled)
        else:
            recommendations.append(Recommendation(op, "valid", "Bounds describe the reported group summaries.", evidence))
    if pooled and pooled.operation == "WEIGHTED MEAN":
        recommendations.append(pooled)
    return tuple(recommendations)
