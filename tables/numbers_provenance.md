# Provenance of generated numbers

Main-grid cells: 540 (expected 540); seeds per cell min 5, max 5.
Diverged runs: 105 of 3963 (a diverged run reports the accuracy of its non-finite model, i.e. chance level).
- sigWins / sigAll: 79 of 80 (attack, baseline) pairs significant in tab_sig
- clean/avg/worstCICIoT: tab_summary column CICIoT2023 (runs ciciot2023/<method>/<tag>/seed)
- clean/avg/worstEdgeIIoT: tab_summary column Edge-IIoTset (runs edgeiiot/<method>/<tag>/seed)
- clean/avg/worstSensIT: tab_summary column SensIT (runs sensit/<method>/<tag>/seed)
- clean/avg/worstFMNIST: tab_summary column F-MNIST (runs fmnist/<method>/<tag>/seed)
- clean/avg/worstFEMNIST: tab_summary column FEMNIST (runs femnist/<method>/<tag>/seed)
- clean/avg/worstCIFAR: tab_summary column CIFAR-10 (runs cifar10/<method>/<tag>/seed)
- acc<Attack><Method>, asr<Attack><Method>, tpr<Attack>AEGIS: mean over the six datasets of the per-dataset seed means (tab_full / tab_asr / summary tpr)
- aegisAvgAll / aegisCleanAll / aegisGapAll: mean over the six datasets of tab_summary AEGIS-FL
- aegisASRmean / fedavgASRmean: mean of tab_asr AEGIS-FL / FedAvg cells (12 columns)
- aegisBenignRejNone: mean benign_reject of <ds>/aegis/none runs
