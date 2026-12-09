-- Remaining useful life at every cycle of the run-to-failure (train) engines.
-- RUL = failure cycle - current cycle, computed with a window MAX.
SELECT c.engine_id,
       u.unit_number,
       c.cycle,
       MAX(c.cycle) OVER (PARTITION BY c.engine_id) - c.cycle AS rul
FROM cycles c
JOIN units u ON u.engine_id = c.engine_id
WHERE u.split = 'train' AND u.dataset = :dataset
ORDER BY c.engine_id, c.cycle;
