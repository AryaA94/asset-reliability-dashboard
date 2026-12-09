-- v_unit_lifetime: how long each engine was observed and whether it failed.
-- Train engines run to failure, so the last cycle is the failure time (failed = 1).
-- Test engines stop before failure, so they are right-censored (failed = 0).
-- For test engines NASA gives the true RUL, so true_life = last cycle + RUL.
CREATE VIEW v_unit_lifetime AS
SELECT
    u.engine_id,
    u.dataset,
    u.split,
    u.unit_number,
    MAX(c.cycle)                                   AS last_cycle,
    COUNT(*)                                       AS n_cycles,
    CASE WHEN u.split = 'train' THEN 1 ELSE 0 END  AS failed,
    CASE WHEN u.split = 'train' THEN MAX(c.cycle)
         ELSE MAX(c.cycle) + u.true_rul_at_end END AS true_life
FROM units u
JOIN cycles c ON c.engine_id = u.engine_id
GROUP BY u.engine_id;

-- v_last_cycle: the latest sensor and setting row for every engine.
CREATE VIEW v_last_cycle AS
SELECT u.dataset, u.split, u.unit_number, u.true_rul_at_end, c.*,
       o.setting_1, o.setting_2, o.setting_3
FROM v_unit_lifetime l
JOIN units u              ON u.engine_id = l.engine_id
JOIN cycles c             ON c.engine_id = l.engine_id AND c.cycle = l.last_cycle
JOIN operating_settings o ON o.engine_id = c.engine_id AND o.cycle = c.cycle;
