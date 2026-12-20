"""Utility functions for the Strofkabot Discord bot."""

from strofkabot.utils.ask_helpers import split_response
from strofkabot.utils.data_processing import (
    calculate_echo_chamber_metrics,
    calculate_monthly_inflation,
    calculate_normalized_entropy,
    calculate_top_n_concentration,
    calculate_yearly_inflation,
    fetch_gdp_data,
    fetch_hdi_data,
    fetch_hourly_activity_data_for_month,
    fetch_hourly_activity_data_for_range,
    fetch_inflation_data,
    get_reaction_trade_data,
    get_reaction_trade_data_for_month,
)
from strofkabot.utils.date_utils import adjust_month, parse_prediction_date
from strofkabot.utils.discord_helpers import (
    calculate_average_preference_share,
    format_clusters_report,
    format_connections_report,
    format_monthly_trade_report,
    format_top_connections_by_user,
    format_yearly_trade_report,
    get_diversity_label,
    get_index_label,
    get_reply_info,
    handle_month_navigation,
    parse_rpm_args,
    send_leaderboard,
    send_most_liked_stats,
    send_personal_stats,
)
from strofkabot.utils.nickname_loader import load_nicknames
from strofkabot.utils.reaction_graph import (
    build_affinity_graph,
    build_reaction_graph,
    compute_all_affinities,
    compute_community_layout,
    compute_node_activity,
    compute_top_connection_per_user,
    detect_communities,
    format_period_string,
    get_rolling_start_month,
)
from strofkabot.utils.visualization import (
    create_activity_heatmap,
    create_gdp_plot,
    create_hdi_plot,
    create_monthly_inflation_plot,
    create_reaction_graph_plot,
    create_yearly_inflation_plot,
)

__all__ = [
    # Ask helpers
    "split_response",
    # Data processing
    "calculate_echo_chamber_metrics",
    "calculate_monthly_inflation",
    "calculate_normalized_entropy",
    "calculate_top_n_concentration",
    "calculate_yearly_inflation",
    "fetch_gdp_data",
    "fetch_hdi_data",
    "fetch_hourly_activity_data_for_month",
    "fetch_hourly_activity_data_for_range",
    "fetch_inflation_data",
    "get_reaction_trade_data",
    "get_reaction_trade_data_for_month",
    # Date utilities
    "adjust_month",
    "parse_prediction_date",
    # Nickname loader
    "load_nicknames",
    # Discord helpers
    "calculate_average_preference_share",
    "format_clusters_report",
    "format_connections_report",
    "format_monthly_trade_report",
    "format_top_connections_by_user",
    "format_yearly_trade_report",
    "get_diversity_label",
    "get_index_label",
    "get_reply_info",
    "handle_month_navigation",
    "parse_rpm_args",
    "send_leaderboard",
    "send_most_liked_stats",
    "send_personal_stats",
    # Reaction graph
    "build_affinity_graph",
    "build_reaction_graph",
    "compute_all_affinities",
    "compute_community_layout",
    "compute_node_activity",
    "compute_top_connection_per_user",
    "detect_communities",
    "format_period_string",
    "get_rolling_start_month",
    # Visualization
    "create_activity_heatmap",
    "create_gdp_plot",
    "create_hdi_plot",
    "create_monthly_inflation_plot",
    "create_reaction_graph_plot",
    "create_yearly_inflation_plot",
]
