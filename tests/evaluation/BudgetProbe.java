package com.fitcore.api.domain.trainer.cost;

import java.math.BigDecimal;
import java.time.Clock;
import java.time.Instant;
import java.time.ZoneOffset;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.IntFunction;

import org.h2.jdbcx.JdbcConnectionPool;
import org.springframework.core.io.FileSystemResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;

/** Standalone integration checks. Compile with scripts.eval.nightqa.probe_ledger, not the backend build. */
public class BudgetProbe {
    private static final Instant START = Instant.parse("2026-12-25T00:00:00Z");
    private static final Instant END = Instant.parse("2027-01-02T00:00:00Z");
    private static final Instant NOW = Instant.parse("2026-12-28T14:59:59Z");
    private static final String MEMBER = "MEMBER";
    private static final String LOW = "WORKOUT";
    private static final String HIGH = "ROUTINE";
    private static int checks;
    private static String[] migrations;
    private final JdbcConnectionPool db;
    private final JdbcTemplate jdbc;
    private final Map<String, String> properties = new HashMap<>();

    BudgetProbe() {
        // Keep the migration session alive. H2 2.4.240 checks IN clauses with
        // that session's comparator even when another connection writes.
        db = JdbcConnectionPool.create("jdbc:h2:mem:" + id() + ";MODE=MySQL;LOCK_TIMEOUT=10000", "sa", "");
        db.setMaxConnections(16);
        jdbc = new JdbcTemplate(db);
        for (String file : migrations) {
            new ResourceDatabasePopulator(new FileSystemResource(file)).execute(db);
        }
        for (String flag : List.of("enabled", "evidence.cycle", "evidence.prices", "evidence.usage",
                "evidence.paid-disabled")) {
            set(flag, "true");
        }
        set("cycle.id", "qa-cycle");
        set("cycle.starts-at", START.toString());
        set("cycle.expires-at", END.toString());
        set("cycle.grant-usd", "53");
        set("cycle.qa-held-usd", "15");
        set("cycle.reserve-usd", "5.30");
        set("cycle.member-limit-usd", "28.02");
        set("cycle.trainer-limit-usd", "4.67");
        set("cycle.external-usd", "0");
        plan("workout", "gpt-5.4-nano", "0.20", "1.25");
        plan("routine", "gpt-5.4-mini", "0.75", "4.50");
        plan("diet", "gpt-5.4", "2.50", "15");
    }

    void plan(String feature, String model, String in, String out) {
        String p = "features." + feature + ".";
        set(p + "model", model);
        set(p + "input-usd-per-million", in);
        set(p + "output-usd-per-million", out);
    }

    static String id() { return UUID.randomUUID().toString(); }

    void set(String key, String value) { properties.put("fit.trainer.cost." + key, value); }

    AiBudgetService service(Instant now) {
        return new AiBudgetService(AiBudgetConfig.read(properties::get), new AiBudgetStore(jdbc),
            new DataSourceTransactionManager(db), Clock.fixed(now, ZoneOffset.UTC));
    }

    static void eq(String label, Object expected, Object actual) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(label + " expected " + expected + ", got " + actual);
        }
        checks++;
    }

    static long micro(String usd) { return new BigDecimal(usd).movePointRight(6).longValueExact(); }

    static String reserve(AiBudgetService service, String request, String pool, String feature) {
        try {
            service.reserve(request, pool, feature);
            return "OK";
        } catch (AiBudgetException e) {
            return e.getReason().name();
        }
    }

    static void race(String label, IntFunction<String> work, Map<String, Integer> expected) throws Exception {
        int n = 12;
        CyclicBarrier barrier = new CyclicBarrier(n);
        try (var pool = Executors.newFixedThreadPool(n)) {
            var futures = new ArrayList<Future<String>>();
            for (int i = 0; i < n; i++) {
                int k = i;
                futures.add(pool.submit(() -> {
                    barrier.await(10, TimeUnit.SECONDS);
                    return work.apply(k);
                }));
            }
            Map<String, Integer> observed = new TreeMap<>();
            for (var f : futures) {
                observed.merge(f.get(20, TimeUnit.SECONDS), 1, Integer::sum);
            }
            eq(label, expected, observed);
        }
    }

    static void boundaries() {
        var test = new BudgetProbe();
        AiBudgetConfig cfg = AiBudgetConfig.read(test.properties::get);
        var low = cfg.plan(LOW).orElseThrow();
        var high = cfg.plan(HIGH).orElseThrow();
        eq("whole-prompt rounding up", 8474L, low.maxCost());
        eq("routine cap", 92160L, high.maxCost());
        eq("diet cap", 153600L, cfg.plan("DIET").orElseThrow().maxCost());
        // Construct a real ledger position within one microdollar of each projected threshold.
        for (int d : List.of(-1, 0, 1)) {
            var warn = position(cfg.cycle(), 16_800_000L + d);
            eq("70% " + d, d < 0 ? "OK" : "WARN", warn.state(cfg.plans()).name());
            var limit = position(cfg.cycle(), 24_750_000L - 92160 + d);
            eq("85% " + d, d < 0 ? null : BudgetBlock.HIGH_COST_LIMIT,
                limit.check(BudgetPool.MEMBER, high).orElse(null));
            eq("low cost at 85%", true, limit.check(BudgetPool.MEMBER, low).isEmpty());
            var stop = position(cfg.cycle(), 30_050_000L - 8474 + d);
            eq("95% " + d, d < 0 ? null : BudgetBlock.CYCLE_STOP,
                stop.check(BudgetPool.TRAINER, low).orElse(null));
            var full = position(cfg.cycle(), 28_020_000L - 8474 + d);
            eq("pool " + d, d > 0 ? BudgetBlock.POOL_LIMIT : null,
                full.check(BudgetPool.MEMBER, low).orElse(null));
        }
        var highCost = position(cfg.cycle(), 24_750_000L);
        System.out.println("DIET at 85%: " + highCost.check(BudgetPool.MEMBER,
            cfg.plan("DIET").orElseThrow()).map(Enum::name).orElse("ALLOWED"));
    }

    static BudgetPosition position(BudgetCycle cycle, long held) {
        long member = Math.min(held, 28_020_000L);
        return new BudgetPosition(cycle, Map.of(
            BudgetPool.MEMBER, new BudgetPosition.PoolUse(0, member),
            BudgetPool.TRAINER, new BudgetPosition.PoolUse(0, held - member)));
    }

    static void evidence() {
        var test = new BudgetProbe();
        var normal = new HashMap<>(test.properties);
        Map.of("enabled", "false", "evidence.prices", "", "evidence.paid-disabled", "false",
            "cycle.grant-usd", "100.01", "cycle.member-limit-usd", "28.03",
            "cycle.trainer-limit-usd", "4.68", "cycle.qa-held-usd", "14.99",
            "cycle.reserve-usd", "5.29", "features.workout.input-usd-per-million", "0",
            "features.workout.max-output", "1537").forEach((k, v) -> {
                test.set(k, v);
                eq("invalid settings " + k, true,
                    !reserve(test.service(NOW), id(), MEMBER, LOW).equals("OK"));
                test.properties.clear();
                test.properties.putAll(normal);
            });
        eq("no unverified rows", 0, test.jdbc.queryForObject(
            "SELECT COUNT(*) FROM ai_budget_reservations", Integer.class));
    }

    static void expiry() {
        var test = new BudgetProbe();
        eq("future", "CYCLE_NOT_STARTED", reserve(test.service(START.minusNanos(1)), id(), MEMBER, LOW));
        eq("open", "OK", reserve(test.service(START), id(), MEMBER, LOW));
        String request = id();
        String hold = test.service(NOW).reserve(request, MEMBER, LOW).reservationId();
        var nextDay = test.service(NOW.plusSeconds(1));
        eq("midnight", 16948L, micro(nextDay.adminView().heldUsd()));
        eq("request reuse", "DUPLICATE_REQUEST", reserve(nextDay, request, MEMBER, LOW));
        eq("before margin", "OK", reserve(test.service(END.minusSeconds(600).minusNanos(1)), id(), MEMBER, LOW));
        for (Instant time : List.of(END.minusSeconds(600), END, END.plusSeconds(1))) {
            eq("expiry", "CYCLE_EXPIRED", reserve(test.service(time), id(), MEMBER, LOW));
        }
        var expired = test.service(END);
        expired.settle(hold, "UNKNOWN", null, null);
        expired.settle(hold, "UNUSED", null, null);
        eq("late release blocked", 25422L, micro(expired.adminView().heldUsd()));
        test.set("cycle.id", "another-grant");
        eq("overlap", "CYCLE_CONFLICT", reserve(test.service(NOW), id(), MEMBER, LOW));
    }

    static void concurrency() throws Exception {
        var test = new BudgetProbe();
        test.set("cycle.member-limit-usd", "0.01");
        race("last available hold", i -> reserve(test.service(NOW), id(), MEMBER, LOW),
             Map.of("OK", 1, "POOL_LIMIT", 11));
        eq("one reserved", 8474L, micro(test.service(NOW).adminView().heldUsd()));
        var combined = new BudgetProbe();
        combined.set("cycle.external-usd", "30.04");
        race("global limit across pools",
             i -> reserve(combined.service(NOW), id(), i % 2 == 0 ? MEMBER : "TRAINER", LOW),
             Map.of("OK", 1, "CYCLE_STOP", 11));
        combined.set("cycle.external-usd", "0");
        eq("stale external use ignored", "CYCLE_STOP", reserve(combined.service(NOW), id(), MEMBER, LOW));
        var duplicate = new BudgetProbe();
        String one = id();
        race("same request", i -> reserve(duplicate.service(NOW), one, MEMBER, LOW),
             Map.of("OK", 1, "DUPLICATE_REQUEST", 11));
        var settling = new BudgetProbe();
        String hold = settling.service(NOW).reserve(id(), MEMBER, LOW).reservationId();
        settling.jdbc.update("INSERT INTO ai_dispatch_claims(reservation_id) VALUES (?)", hold);
        race("idempotent settlement", i -> {
            settling.service(NOW).settle(hold, "SETTLED", 750, 19);
            return "OK";
        }, Map.of("OK", 12));
        eq("one charge", 174L, micro(settling.service(NOW).adminView().committedUsd()));
        settling.service(NOW).settle(hold, "SETTLED", 751, 19);
        eq("conflict retains full hold", 8474L, micro(settling.service(NOW).adminView().heldUsd()));
    }

    static void hundredDollarGrant() {
        var test = new BudgetProbe();
        test.set("cycle.grant-usd", "100");
        test.set("cycle.member-limit-usd", "60");
        test.set("cycle.trainer-limit-usd", "10");
        test.set("cycle.qa-held-usd", "20");
        test.set("cycle.reserve-usd", "10");
        var s = test.service(NOW);
        eq("100 dollar grant", "OK", reserve(s, id(), MEMBER, LOW));
        var snapshot = s.adminView();
        eq("all development funds held", 20_000_000L, micro(snapshot.qaHeldUsd()));
        eq("reserve protected", 10_000_000L, micro(snapshot.reserveUsd()));
        eq("remaining below cutoff", 64_991_525L, micro(snapshot.remainingUsd()));
        test.set("cycle.external-usd", "40");
        eq("70% grant", "WARN", test.service(NOW).adminView().state().name());
        test.set("cycle.external-usd", "55");
        eq("85% restrict", "HIGH_COST_LIMIT", reserve(test.service(NOW), id(), MEMBER, HIGH));
        eq("85% ordinary", "OK", reserve(test.service(NOW), id(), MEMBER, LOW));
        test.set("cycle.external-usd", "65");
        eq("95% any", "CYCLE_STOP", reserve(test.service(NOW), id(), "TRAINER", LOW));
        test.set("cycle.qa-held-usd", "19.99");
        eq("development minimum", "CONFIG_INVALID", reserve(test.service(NOW), id(), MEMBER, LOW));
    }

    static void inFlightDispatch() throws Exception {
        var test = new BudgetProbe();
        var service = test.service(NOW);
        String hold = service.reserve(id(), MEMBER, LOW).reservationId();
        // Same lock and ordering as the non-SQLite dispatch path. Delay the commit
        // while a second connection attempts to release the same hold.
        try (var worker = Executors.newSingleThreadExecutor(); var db = test.db.getConnection()) {
            db.setAutoCommit(false);
            try (var lock = db.prepareStatement("SELECT lock_id FROM ai_budget_lock WHERE lock_id=1 FOR UPDATE");
                 var claim = db.prepareStatement("INSERT INTO ai_dispatch_claims(reservation_id) VALUES (?)")) {
                try (var rows = lock.executeQuery()) {
                    eq("lock present", true, rows.next());
                }
                claim.setString(1, hold);
                eq("claim written", 1, claim.executeUpdate());
                var started = new CountDownLatch(1);
                var release = worker.submit(() -> {
                    started.countDown();
                    service.settle(hold, "UNUSED", null, null);
                });
                try {
                    eq("settling", true, started.await(5, TimeUnit.SECONDS));
                    release.get(150, TimeUnit.MILLISECONDS);
                    throw new AssertionError("Release finished before dispatch commit");
                } catch (TimeoutException expected) {
                    db.commit();
                } finally {
                    db.rollback();
                }
                release.get(10, TimeUnit.SECONDS);
            }
        }
        eq("uncommitted claim cannot race release", 8474L, micro(service.adminView().heldUsd()));
    }

    static void receipts() {
        for (String scenario : List.of("UNKNOWN", "negative", "large", "empty", "unused")) {
            var test = new BudgetProbe();
            var s = test.service(NOW);
            String hold = s.reserve(id(), MEMBER, LOW).reservationId();
            switch (scenario) {
                case "UNKNOWN" -> s.settle(hold, "UNKNOWN", null, null);
                case "negative" -> s.settle(hold, "SETTLED", 5, -7);
                case "large" -> s.settle(hold, "SETTLED", 32769, 1);
                case "empty" -> s.settle(hold, "SETTLED", null, null);
                case "unused" -> s.settle(hold, "UNUSED", null, null);
            }
            eq("held " + scenario, scenario.equals("unused") ? 0L : 8474L, micro(s.adminView().heldUsd()));
            eq("committed " + scenario, 0L, micro(s.adminView().committedUsd()));
        }
        var test = new BudgetProbe();
        var s = test.service(NOW);
        String hold = s.reserve(id(), MEMBER, LOW).reservationId();
        test.jdbc.update("INSERT INTO ai_dispatch_claims(reservation_id) VALUES (?)", hold);
        s.settle(hold, "UNUSED", null, null);
        eq("UNUSED conflicts with existing dispatch claim", 8474L, micro(s.adminView().heldUsd()));
    }

    public static void main(String[] args) throws Exception {
        migrations = args;
        try {
            boundaries();
            evidence();
            expiry();
            concurrency();
            hundredDollarGrant();
            receipts();
            inFlightDispatch();
        } finally {
            System.out.println("Passed ledger checks: " + checks);
        }
    }
}
