# Reference data

`nifty50_membership_intervals.csv`: which companies were NIFTY 50 members, and when (columns: `current_symbol`, `symbol_at_entry`, `start`, `end`, `company`; an empty `end` means still a member).

- **Source:** https://github.com/marketcalls/india-index-pit-universe (commit `10bd1e25f93327b8b2d5f199ffcdc23bfe4c9b97`, file `broad/intervals/NIFTY50.csv`), MIT licence (see `LICENSE.marketcalls-india-index-pit-universe`).
- **Status:** an independent reconstruction from public announcements. It is not official NSE data and may contain errors. Spot-check it against NSE Indices press releases before you rely on it.
- **Coverage:** from 1 January 2015.
