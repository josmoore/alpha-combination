# Reproduce the signal-combination results. Local targets need only Python 3 with numpy and pandas.
# Cluster targets run on BYU Fulton through fulton.sh (run `make login` first; set FULTON_USER if you are not josmoore).

.PHONY: reproduce tables costs login prep base bab junk ridge signals fixes pm25 export cluster

reproduce: tables costs          ## local: rebuild every report table from final/report_series.csv.gz

tables:                          ## performance and weight-share tables -> final/gdoc_perf.csv, final/gdoc_weights.csv
	python3 gdoc_tables_local.py

costs:                           ## turnover, break-even cost and net IR -> final/costs.csv
	python3 cost_table_local.py

login:                           ## open the Fulton SSH session (password + Duo; stays open 8 hours)
	./fulton.sh login

prep:                            ## 1. prepared sf-quant panels, assets and CRSP return recovery (data_prep/prepared)
	./fulton.sh submit prep

base:                            ## 2. alphas, observations, regressions, then EA and AMRW on core 3 and core 3 + momentum
	./fulton.sh submit pilot
	./fulton.sh submit full

bab:                             ## 3. betting-against-beta alpha
	./fulton.sh submit bab

junk:                            ## 4. noise ("junk") signals for the robustness test, and their backtests
	./fulton.sh submit junk

ridge:                           ## 5. expanding-window ridge fits on core 3 and core 3 + momentum (used by Anchor)
	./fulton.sh submit regjunk

signals:                         ## 6. five extra signals, long-short screen, survivors, ridge fits, EA and AMRW on all nine
	./fulton.sh submit allsig

fixes:                           ## 7. MPM, Anchor (and MIR) on core 3 and all nine signals
	./fulton.sh submit fixes

pm25:                            ## 8. MPM and Anchor on core 3 + momentum
	./fulton.sh submit pm25

export:                          ## 9. collect every daily series into results/report/junk_series.csv and download it
	./fulton.sh junkx

cluster: prep base bab junk ridge signals fixes pm25 export reproduce   ## everything, in order
