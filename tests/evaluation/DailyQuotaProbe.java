package com.fitcore.api.domain.trainer.paid;

import java.time.Clock;
import java.time.Instant;
import java.time.ZoneOffset;
import java.util.*;
import java.util.concurrent.*;

import org.h2.jdbcx.JdbcConnectionPool;
import org.springframework.core.io.FileSystemResource;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.jdbc.datasource.init.ResourceDatabasePopulator;

import static com.fitcore.api.domain.trainer.paid.PaidAiFeature.*;

/** Use --daily with scripts.eval.nightqa.probe_ledger. No application or user data. */
public class DailyQuotaProbe {
    private static final Instant BEFORE = Instant.parse("2026-12-28T14:59:59Z");
    private static final String MEMBER = UUID.randomUUID().toString();
    private static final String OTHER = UUID.randomUUID().toString();
    private static final String TRAINER = UUID.randomUUID().toString();
    private static final String SECOND = UUID.randomUUID().toString();
    private static final List<String> BOTH = List.of(SECOND, TRAINER, SECOND);
    private static final Set<PaidAiFeature> PAIR = Set.of(WORKOUT, DIET);
    private static int checks;
    private final JdbcConnectionPool pool;
    private final JdbcTemplate jdbc;

    DailyQuotaProbe(String migration) {
        pool = JdbcConnectionPool.create("jdbc:h2:mem:" + UUID.randomUUID()
            + ";MODE=MySQL;LOCK_TIMEOUT=10000", "sa", "");
        pool.setMaxConnections(16);
        jdbc = new JdbcTemplate(pool);
        jdbc.execute("CREATE TABLE user_profiles(user_id CHAR(36) PRIMARY KEY)");
        for (String id : List.of(MEMBER, OTHER, TRAINER, SECOND)) {
            jdbc.update("INSERT INTO user_profiles VALUES (?)", id);
        }
        new ResourceDatabasePopulator(new FileSystemResource(migration)).execute(pool);
    }

    PaidAiLedger ledger(Instant when) {
        return new PaidAiLedger(jdbc, new DataSourceTransactionManager(pool), 80, 160, 200,
            Clock.fixed(when, ZoneOffset.UTC));
    }

    static void eq(String what, Object expected, Object actual) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(what + " expected " + expected + ", got " + actual);
        }
        checks++;
    }

    int calls(String key) {
        return jdbc.queryForObject("SELECT reserved_calls FROM ai_request_limits WHERE bucket_key=?"
            + " AND usage_date='2026-12-28'", Integer.class, key);
    }

    void allCaps() {
        PaidAiLedger ledger = ledger(BEFORE);
        var caps = Map.of(ROUTINE, 5, DIET, 10, WORKOUT, 15, SUPPLEMENT, 10, IMAGE, 3);
        caps.forEach((feature, limit) -> {
            for (int i = 1; i <= limit; i++) {
                eq(feature + " #" + i, true, ledger.reserve(MEMBER, BOTH, Set.of(feature)));
            }
            eq("denied " + feature, false, ledger(BEFORE).reserve(MEMBER, List.of(SECOND), Set.of(feature)));
        });
        eq("all caps", caps, ledger.usage(MEMBER, BOTH).used());
        for (String key : List.of("GLOBAL", "ACCOUNT:" + MEMBER, "TRAINER:" + TRAINER, "TRAINER:" + SECOND)) {
            eq("shared usage and trainer deduplication", 43, calls(key));
        }
        eq("independent member", true, ledger.reserve(OTHER, BOTH, PAIR));
        eq("KST date", "2026-12-28", ledger.usage(MEMBER, BOTH).day().toString());
        eq("seconds to KST midnight", 1L, ledger.secondsUntilReset());
        var next = ledger(BEFORE.plusSeconds(1));
        eq("new day", "2026-12-29", next.usage(MEMBER, BOTH).day().toString());
        eq("new usage", 0, next.usage(MEMBER, BOTH).used().values().stream().mapToInt(n -> n).sum());
        eq("new request", true, next.reserve(MEMBER, BOTH, PAIR));
        eq("old counts unchanged", 44, calls("GLOBAL"));
    }

    void lastSlot() throws Exception {
        var ledger = ledger(BEFORE);
        for (int i = 0; i < 9; i++) {
            eq("initial diet", true, ledger.reserve(MEMBER, BOTH, Set.of(DIET)));
        }
        CyclicBarrier gate = new CyclicBarrier(12);
        try (var workers = Executors.newFixedThreadPool(12)) {
            var jobs = new ArrayList<Future<Boolean>>();
            for (int i = 0; i < 12; i++) {
                jobs.add(workers.submit(() -> {
                    gate.await(10, TimeUnit.SECONDS);
                    return ledger(BEFORE).reserve(MEMBER, BOTH, PAIR);
                }));
            }
            int accepted = 0;
            for (var job : jobs) {
                if (job.get(15, TimeUnit.SECONDS)) {
                    accepted++;
                }
            }
            eq("one composite winner", 1, accepted);
        }
        var used = ledger.usage(MEMBER, BOTH).used();
        eq("last diet", 10, used.get(DIET));
        eq("losers consume no workout", 1, used.get(WORKOUT));
        eq("failed reservations rolled back", 10, calls("GLOBAL"));
        eq("single workout available", true, ledger.reserve(MEMBER, BOTH, Set.of(WORKOUT)));
    }

    public static void main(String[] args) throws Exception {
        new DailyQuotaProbe(args[0]).allCaps();
        new DailyQuotaProbe(args[0]).lastSlot();
        System.out.println("Passed daily quota checks: " + checks);
    }
}
