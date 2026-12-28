package com.fitcore.api.domain.trainer.paid;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fitcore.api.domain.trainer.privacy.ConsentPurpose;
import com.fitcore.api.domain.user.entity.UserProfileEntity;
import com.fitcore.api.domain.user.enums.UserStatus;
import com.fitcore.api.domain.user.repository.UserRepository;
import com.fitcore.api.global.auth.PrincipalDetails;
import com.fitcore.api.global.auth.jwt.JwtFilter;
import com.fitcore.api.global.auth.jwt.TokenProvider;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.time.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.webmvc.test.autoconfigure.AutoConfigureMockMvc;
import org.springframework.http.*;
import org.springframework.http.client.HttpComponentsClientHttpRequestFactory;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.mock.http.client.*;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.test.context.*;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder;

/** Synthetic H2 only. The HTTP factory is the sole model transport and returns no receipt. */
@SpringBootTest(properties = {
    "fit.trainer.enabled=true", "fit.trainer.sharing-enabled=true",
    "FITCORE_AI_INTERNAL_TOKEN=offline-fixture-no-network-synthetic-approval",
    "ai.paid.account-per-day=2", "ai.paid.trainer-per-day=10", "ai.paid.global-per-day=20",
    "fit.trainer.cost.enabled=true",
    "fit.trainer.cost.evidence.cycle=true", "fit.trainer.cost.evidence.usage=true",
    "fit.trainer.cost.evidence.prices=true", "fit.trainer.cost.evidence.paid-disabled=true",
    "fit.trainer.cost.cycle.id=qa-offline", "fit.trainer.cost.cycle.grant-usd=53",
    "fit.trainer.cost.cycle.qa-held-usd=15", "fit.trainer.cost.cycle.reserve-usd=5.30",
    "fit.trainer.cost.cycle.member-limit-usd=0.01", "fit.trainer.cost.cycle.trainer-limit-usd=0",
    "fit.trainer.cost.cycle.external-usd=0",
    "fit.trainer.cost.features.workout.model=gpt-5.4-nano",
    "fit.trainer.cost.features.workout.input-usd-per-million=0.20",
    "fit.trainer.cost.features.workout.output-usd-per-million=1.25"
})
@AutoConfigureMockMvc
@ActiveProfiles("test")
class ConsentBudgetProbeTest {
    private static final String CONSENT = "/api/trainer/privacy/consents/SERVICE";
    private static final String MEMBERS = "/api/trainer/members";
    private static final String USAGE = "/api/trainer/ai-budget/me";
    private static final String BODY = "{\"text\":\"row 8 reps\"}";
    private final ObjectMapper json = new ObjectMapper();
    @Autowired MockMvc mvc;
    @Autowired JdbcTemplate db;
    @Autowired UserRepository users;
    @Autowired TokenProvider tokens;
    @MockitoBean HttpComponentsClientHttpRequestFactory aiRequestFactory;

    @DynamicPropertySource
    static void cycle(DynamicPropertyRegistry properties) {
        var day = LocalDate.now(ZoneOffset.UTC);
        properties.add("fit.trainer.cost.cycle.starts-at", () -> day.minusDays(1)+"T00:00:00Z");
        properties.add("fit.trainer.cost.cycle.expires-at", () -> day.plusDays(1)+"T00:00:00Z");
    }

    String user(String role) {
        var id = users.saveAndFlush(UserProfileEntity.builder().email(UUID.randomUUID()+"@qa.invalid")
            .status(UserStatus.ACTIVE).build()).getUserId();
        db.update("UPDATE user_profiles SET account_role = ? WHERE user_id = ?", role, id);
        return id;
    }

    String token(String id) {
        var principal = new PrincipalDetails(users.findById(id).orElseThrow());
        return "Bearer " + tokens.createToken(new UsernamePasswordAuthenticationToken(principal, null, List.of()), null);
    }

    String request(String auth, MockHttpServletRequestBuilder req, int expected) throws Exception {
        var r = mvc.perform(req.header(JwtFilter.AUTHORIZATION_HEADER, auth)
            .contentType(MediaType.APPLICATION_JSON)).andReturn().getResponse();
        assertThat(r.getStatus()).as("HTTP status").isEqualTo(expected);
        return r.getContentAsString(StandardCharsets.UTF_8);
    }

    void approve(String trainer, String member) throws Exception {
        var code = json.readTree(request(trainer, post(MEMBERS+"/code"), 200)).get("code").asText();
        String body = json.writeValueAsString(Map.of("code", code));
        var application = request(member, post(MEMBERS+"/applications").content(body), 200);
        String id = json.readTree(application).get("applicationId").asText();
        request(trainer, post(MEMBERS+"/{id}/approve", id), 200);
    }

    void consent(String member) throws Exception {
        request(member, put(CONSENT).content(json.writeValueAsString(
            Map.of("confirmed", true, "version", ConsentPurpose.SERVICE.version()))), 200);
    }

    void parse(String member, int expected) throws Exception {
        request(member, post("/api/ai/parse-log").content(BODY), expected);
    }

    int total(String sql) { return db.queryForObject(sql, Integer.class); }

    void usage(String member, boolean approved, int expected) throws Exception {
        var body = json.readTree(request(member, get(USAGE), 200));
        assertThat(body.get("approved").asBoolean()).isEqualTo(approved);
        Set<String> found = new HashSet<>();
        for (var limit : body.get("limits")) {
            String feature = limit.get("feature").asText();
            found.add(feature);
            boolean used = feature.equals("DIET") || feature.equals("WORKOUT");
            assertThat(limit.get("used").asInt()).as(feature).isEqualTo(used ? expected : 0);
        }
        assertThat(found).containsExactlyInAnyOrder("DIET","WORKOUT","SUPPLEMENT","IMAGE","ROUTINE");
    }

    @Test
    void withdrawalDuringDispatchAndReapprovalDoNotReleaseCreditOrResetDailyCounts() throws Exception {
        String coachId = user("TRAINER"), memberId = user("MEMBER");
        db.update("INSERT INTO trainer_member_capacities(trainer_id,max_members,updated_at) VALUES (?,1,?)",
                  coachId, LocalDateTime.now());
        String coach = token(coachId), original = token(memberId);
        var sent = new AtomicInteger();
        var started = new CountDownLatch(1);
        var release = new CountDownLatch(1);
        when(aiRequestFactory.createRequest(any(), any())).thenAnswer(invocation -> {
            sent.incrementAndGet();
            var rid = db.queryForObject("SELECT reservation_id FROM ai_budget_reservations WHERE status='HELD'",
                                        String.class);
            db.update("INSERT INTO ai_dispatch_claims(reservation_id) VALUES (?)", rid);
            started.countDown();
            assertThat(release.await(15, TimeUnit.SECONDS)).isTrue();
            var reply = new MockClientHttpResponse(
                "{\"diet_logs\":[],\"overall_summary\":\"ok\"}".getBytes(StandardCharsets.UTF_8),HttpStatus.OK);
            reply.getHeaders().setContentType(MediaType.APPLICATION_JSON);
            var req = new MockClientHttpRequest(invocation.<HttpMethod>getArgument(1), invocation.<URI>getArgument(0));
            req.setResponse(reply);
            return req;
        });
        consent(original);
        approve(coach, original);
        usage(original, true, 0);
        try (var worker = Executors.newSingleThreadExecutor()) {
            var pending = worker.submit(() -> { parse(original, 200); return true; });
            try {
                assertThat(started.await(10, TimeUnit.SECONDS)).isTrue();
                request(original, delete(CONSENT), 200);
                parse(original,403);
                parse(token(memberId),403);
                usage(original, false, 1);
                assertThat(sent.get()).isOne();
                assertThat(total("SELECT COUNT(*) FROM ai_budget_reservations WHERE status='HELD'")).isOne();
            } finally {
                release.countDown();
            }
            assertThat(pending.get(15,TimeUnit.SECONDS)).isTrue();
        }
        consent(original);
        parse(original,403);
        usage(original,false,1);
        approve(coach,original);
        usage(original,true,1);
        parse(original,503); // two 8474-microdollar calls do not fit the one-cent pool
        usage(original,true,2); // count reserved before monetary refusal
        parse(original,429); // daily account limit reached
        usage(original,true,2);
        assertThat(sent.get()).isOne();
        assertThat(total("SELECT COUNT(*) FROM ai_budget_reservations")).isOne();
        assertThat(total("SELECT reserved_micro FROM ai_budget_reservations WHERE status='UNKNOWN'")).isEqualTo(8474);
        assertThat(total("SELECT COUNT(*) FROM ai_dispatch_claims")).isOne();
    }
}
