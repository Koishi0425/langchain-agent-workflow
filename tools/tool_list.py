from tools.calc_tool import calculator
from tools.compare_tool import compare_packages
from tools.isp_tool import quote_isp_packages, quote_isp_packages_json
from tools.product_tool import query_products
from tools.intl_route_tool import estimate_intl_route_optimization
from tools.rule_engine import classify_sales_scene
from tools.sd_wan_tool import quote_sd_wan_packages, quote_sd_wan_packages_json
from tools.requirement_parser import parse_requirements
from tools.search_tool import search_internet

ALL_TOOLS = [
    calculator,
    classify_sales_scene,
    compare_packages,
    parse_requirements,
    query_products,
    quote_isp_packages,
    quote_isp_packages_json,
    quote_sd_wan_packages,
    quote_sd_wan_packages_json,
    estimate_intl_route_optimization,
    search_internet
]
