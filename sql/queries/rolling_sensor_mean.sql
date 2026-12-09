-- Trailing 5-cycle rolling average of sensor s11 for one engine.
-- Parameters: :engine_id
SELECT engine_id,
       cycle,
       s11,
       AVG(s11) OVER (
           PARTITION BY engine_id ORDER BY cycle
           ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
       ) AS s11_rolling_5
FROM cycles
WHERE engine_id = :engine_id
ORDER BY cycle;
