-- Schema for the C-MAPSS data. One row in `units` per engine (train or test).
DROP VIEW IF EXISTS v_last_cycle;
DROP VIEW IF EXISTS v_unit_lifetime;
DROP TABLE IF EXISTS operating_settings;
DROP TABLE IF EXISTS cycles;
DROP TABLE IF EXISTS units;

CREATE TABLE units (
    engine_id     INTEGER PRIMARY KEY,
    dataset       TEXT    NOT NULL,             -- e.g. 'FD001'
    split         TEXT    NOT NULL CHECK (split IN ('train', 'test')),
    unit_number   INTEGER NOT NULL,             -- unit id inside the raw file
    true_rul_at_end INTEGER,                    -- test only: NASA's RUL after the last observed cycle
    UNIQUE (dataset, split, unit_number)
);

-- Sensor readings: one row per engine per cycle.
CREATE TABLE cycles (
    engine_id INTEGER NOT NULL REFERENCES units(engine_id),
    cycle     INTEGER NOT NULL,
    s1 REAL, s2 REAL, s3 REAL, s4 REAL, s5 REAL, s6 REAL, s7 REAL,
    s8 REAL, s9 REAL, s10 REAL, s11 REAL, s12 REAL, s13 REAL, s14 REAL,
    s15 REAL, s16 REAL, s17 REAL, s18 REAL, s19 REAL, s20 REAL, s21 REAL,
    PRIMARY KEY (engine_id, cycle)
);

-- The three operating-setting columns, kept separate from the sensors.
CREATE TABLE operating_settings (
    engine_id INTEGER NOT NULL REFERENCES units(engine_id),
    cycle     INTEGER NOT NULL,
    setting_1 REAL, setting_2 REAL, setting_3 REAL,
    PRIMARY KEY (engine_id, cycle)
);
