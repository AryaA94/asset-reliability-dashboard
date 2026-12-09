-- Rank test engines by NASA's true remaining life (most urgent first).
-- Uses a window function (RANK) over the joined view.
SELECT u.dataset,
       u.unit_number,
       l.last_cycle,
       u.true_rul_at_end,
       RANK() OVER (PARTITION BY u.dataset ORDER BY u.true_rul_at_end ASC) AS urgency_rank
FROM units u
JOIN v_unit_lifetime l ON l.engine_id = u.engine_id
WHERE u.split = 'test'
ORDER BY u.dataset, urgency_rank, u.unit_number;
