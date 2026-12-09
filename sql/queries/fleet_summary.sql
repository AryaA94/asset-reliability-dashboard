-- Fleet summary per dataset and split: engine count and lifetime statistics.
SELECT dataset,
       split,
       COUNT(*)                   AS n_engines,
       SUM(failed)                AS n_failed,
       MIN(last_cycle)            AS min_last_cycle,
       ROUND(AVG(last_cycle), 2)  AS mean_last_cycle,
       MAX(last_cycle)            AS max_last_cycle
FROM v_unit_lifetime
GROUP BY dataset, split
ORDER BY dataset, split;
