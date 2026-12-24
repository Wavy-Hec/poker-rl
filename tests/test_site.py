"""Open the website in Chrome and play a few hands. Skipped where Playwright isn't installed."""

import json
import re
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).parent.parent
SITE = "http://poker.test/poker-rl/"
FASTER = """
    const wait = setTimeout, now = performance.now.bind(performance);
    window.setTimeout = (f, ms) => wait(f, ms / 20);
    performance.now = () => 20 * now();
"""
LOOK = "() => [...document.querySelectorAll('.seat, #board, #moves')].map((el) => el.innerHTML).join()"


def answer(route):
    """Hand out the files like the website does: web/ goes over the ones from the server."""
    name = route.request.url.removeprefix(SITE).split("?")[0].removeprefix("static/") or "index.html"
    file = ROOT / "web" / name
    route.fulfill(path=file if file.exists() else ROOT / "server" / "static" / name)


@pytest.fixture(params=[(1280, 800), (375, 553)], ids=["laptop", "small phone"])
def page(request):
    width, height = request.param
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", answer)
        page.add_init_script(FASTER)
        page.goto(SITE)
        yield page
        browser.close()
        assert errors == []


def buttons(page):
    """Wait for your options, and until the page no longer takes a click for a double click."""
    page.wait_for_selector("#moves button")
    page.wait_for_timeout(25)
    return page.locator("#moves button")


def play_until(page, wanted):
    """Call or check, if need be for several hands, until there is a button that says `wanted`."""
    for _ in range(100):
        offered = " ".join(buttons(page).all_inner_texts())
        if wanted in offered:
            return
        page.keyboard.press("n" if "Next hand" in offered else "c")
    pytest.fail(f'There was never a button that says "{wanted}".')


def test_the_bots_sit_down_in_the_order_of_the_list(page):
    names = [bot["name"] for bot in json.loads((ROOT / "web" / "bots" / "bots.json").read_text())]
    names += [names[-1]] * (5 - len(names))
    buttons(page)
    assert page.locator(".trained").all_inner_texts() == ["", *(f"{name} steps" for name in names)]


def test_the_count_is_the_sum_of_the_hands(page):
    total = 0
    for _ in range(4):
        play_until(page, "Next hand")
        result = re.search(r"You (gained|lost) (\d+)", page.inner_text("#message"))
        if result:
            total += int(result[2]) if result[1] == "gained" else -int(result[2])
        count = f"{abs(total)} chip{'s' if abs(total) > 1 else ''} {'up' if total > 0 else 'down'}"
        assert (count if total else "even") in page.inner_text("#count")
        buttons(page).first.click()
    play_until(page, "Next hand")
    page.click("text=Start over")
    buttons(page)
    assert "After" not in page.inner_text("#count") or "After 1 hand " in page.inner_text("#count")


def test_cards_are_dealt_after_starting_over(page):
    page.emulate_media(reduced_motion="no-preference")
    play_until(page, "Next hand")
    dealt = page.evaluate("""() => {
        document.querySelector("[data-cmd=start_over]").click();
        return document.getAnimations().filter(({ effect }) => effect.target.matches(".hand")).length;
    }""")
    assert dealt == 6


@pytest.mark.parametrize("trouble", [
    "Object.defineProperty(window, 'sessionStorage', { get() { throw new Error('blocked'); } })",
    "sessionStorage['poker-rl'] = '{\"hand\": 3}'",
    "sessionStorage['poker-rl'] = 'nonsense'",
], ids=["storage blocked", "half a save", "damaged save"])
def test_trouble_with_the_saved_hand_does_not_stop_the_game(page, trouble):
    page.add_init_script(trouble)
    page.reload()
    play_until(page, "Next hand")


def test_the_page_says_so_when_a_part_of_it_is_missing(page):
    page.route("**/chips.js", lambda route: route.fulfill(status=403))
    page.reload()
    page.wait_for_selector("text=Please reload the page.", timeout=10_000)


def test_a_move_for_an_earlier_decision_does_not_count(page):
    play_until(page, "All in")
    before = page.evaluate(LOOK)
    page.evaluate("import('./static/connection.js').then(({ send }) => send({ action: 1, decision: -1 }))")
    assert page.evaluate(LOOK) == before


def test_you_see_your_cards_when_you_have_to_decide(page):
    play_until(page, "All in")
    assert cards_are_in_sight(page)
    # The same after turning the phone
    size = page.viewport_size
    page.set_viewport_size({"width": size["height"], "height": size["width"]})
    page.wait_for_timeout(200)
    assert cards_are_in_sight(page)


def cards_are_in_sight(page):
    cards = page.locator("#seat-0 .hand").bounding_box()
    options = page.locator("#moves button").first.bounding_box()
    return cards["y"] >= 0 and cards["y"] + cards["height"] <= options["y"] + 3


def test_the_sentence_about_a_line_of_the_history_is_in_sight(page):
    play_until(page, "Next hand")
    number = page.locator("#history li:not(.marked)", has=page.locator(".bar")).first.get_attribute("data-line")
    line = page.locator(f'#history [data-line="{number}"]')
    sentence = line.locator("p").text_content()
    line.click()
    assert is_in_sight(page, sentence)
    # On a phone the window gets taller when the address bar slides away
    size = page.viewport_size
    page.set_viewport_size({"width": size["width"], "height": size["height"] + 60})
    page.wait_for_timeout(200)
    assert is_in_sight(page, sentence)


def test_the_history_tells_what_the_most_trained_bot_does_with_your_cards(page):
    for _ in range(20):  # you have no move of your own if everyone folds to your big blind
        play_until(page, "Next hand")
        if page.locator("#history li.yours").count():
            break
        buttons(page).first.click()
    best = json.loads((ROOT / "web" / "bots" / "bots.json").read_text())[-1]["name"]
    line = page.locator("#history li.yours").first
    line.click()
    sentence = line.locator("p").text_content()
    assert sentence.startswith(f"With your cards the {best} bot ")
    assert is_in_sight(page, sentence)
    assert sum(int(share) for share in re.findall(r"(\d+)%", sentence)) == pytest.approx(100, abs=2)


def is_in_sight(page, sentence):
    boxes = [p.bounding_box() for p in page.locator("p:visible", has_text=sentence).all()]
    return any(box["y"] >= 0 and box["y"] + box["height"] <= page.viewport_size["height"] for box in boxes)


def test_the_next_hand_stays_in_reach_while_you_read_the_history(page):
    if page.viewport_size["width"] > 960:
        pytest.skip("Only a phone has the history below the table.")
    play_until(page, "Next hand")
    page.set_viewport_size({"width": 375, "height": 200})  # so low that even a short history has to scroll
    page.click("text=See every move")
    button, hint = page.locator("#moves button").bounding_box(), page.locator("#hint").bounding_box()
    assert 0 <= button["y"] and button["y"] + button["height"] <= hint["y"]
    page.evaluate("scrollTo(0, document.body.scrollHeight)")
    assert page.locator("#moves button").bounding_box()["y"] >= 0


def test_only_after_reading_the_history_a_new_hand_moves_the_page(page):
    deal = "() => { document.querySelector('#moves button').click(); return scrollY; }"
    page.set_viewport_size({"width": 667, "height": 375})  # a phone on its side
    play_until(page, "Next hand")
    before = page.evaluate("scrollY")
    assert page.evaluate(deal) == before
    play_until(page, "Next hand")
    page.evaluate("scrollTo(0, document.body.scrollHeight)")
    page.evaluate(deal)
    assert page.locator("#board").bounding_box()["y"] > -1


def test_a_refresh_finds_the_same_hand_with_both_buttons_beside_each_other(page):
    # Play until you are the dealer and have to act, because then both lie in front of you.
    my_turn_as_dealer = """() => {
        const { button, toSpeak, result } = JSON.parse(sessionStorage["poker-rl"]);
        return button === 0 && toSpeak[0] === 0 && !result;
    }"""
    for _ in range(100):
        buttons(page)
        if page.evaluate(my_turn_as_dealer):
            break
        page.keyboard.press("c")
        page.keyboard.press("n")
    else:
        pytest.fail("You never had to act as the dealer.")
    before = page.evaluate(LOOK)
    page.reload()
    buttons(page)
    assert page.evaluate(LOOK) == before
    dealer, action = page.locator("#dealer").bounding_box(), page.locator("#action").bounding_box()
    assert abs(action["x"] - dealer["x"] - dealer["width"]) < 1
