-- Average of key sensors in the first 20 cycles vs the last 20 cycles of each
-- train engine, averaged over the fleet: a quick check of which way sensors drift.
WITH positioned AS (
    SELECT c.*,
           ROW_NUMBER() OVER (PARTITION BY c.engine_id ORDER BY c.cycle ASC)  AS from_start,
           ROW_NUMBER() OVER (PARTITION BY c.engine_id ORDER BY c.cycle DESC) AS from_end
    FROM cycles c
    JOIN units u ON u.engine_id = c.engine_id
    WHERE u.split = 'train' AND u.dataset = :dataset
)
SELECT 'first_20' AS phase,
       ROUND(AVG(s4), 3) AS s4, ROUND(AVG(s7), 3) AS s7,
       ROUND(AVG(s11), 3) AS s11, ROUND(AVG(s12), 3) AS s12
FROM positioned WHERE from_start <= 20
UNION ALL
SELECT 'last_20',
       ROUND(AVG(s4), 3), ROUND(AVG(s7), 3),
       ROUND(AVG(s11), 3), ROUND(AVG(s12), 3)
FROM positioned WHERE from_end <= 20;
