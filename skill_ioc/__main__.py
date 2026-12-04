from __future__ import annotations

import os

from cyclopts import App

main_app = App(name="skill-ioc", help="Tide/surge skill assessment against IOC tide gauges")
main_app.command("skill_ioc._cli:cli_assess", name="assess")
main_app.command("skill_ioc._cli:cli_page", name="page")
main_app.command("skill_ioc._cli:cli_dashboard", name="dashboard")
main_app.command("skill_ioc._cli:cli_dashboard_demo", name="dashboard-demo")


def main() -> None:
    if os.environ.get("DEBUG"):
        main_app(exit_on_error=False)
    else:
        main_app(exit_on_error=True)


if __name__ == "__main__":
    main()
