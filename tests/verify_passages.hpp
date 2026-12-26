// Text for TEST 3A. The last six tokens of each passage are checked, the rest is history.
#pragma once

inline constexpr const char* kVerifyPassages[] = {
    "The harbour froze early that winter, and the ferries stopped running a week before anyone expected it. People who "
    "lived on the far side walked across the ice in the mornings, carrying their lunch and a dry pair of socks.",

    "def merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in "
    "intervals:\n        if merged and start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n"
    "        else:\n            merged.append([start, end])\n    return merged\n",

    "{\"order\": 48213, \"customer\": {\"name\": \"Ines Duarte\", \"city\": \"Porto\"}, \"items\": [{\"sku\": \"LMP-20\", "
    "\"qty\": 2, \"price\": 18.5}, {\"sku\": \"CBL-03\", \"qty\": 1, \"price\": 6.25}], \"total\": 43.25, \"paid\": true}",

    "\xE6\x98\xA5\xE5\xA4\xA9\xE6\x9D\xA5\xE4\xBA\x86\xEF\xBC\x8C\xE5\xA4\xA9\xE6\xB0\x94\xE6\x85\xA2\xE6\x85\xA2\xE5\x8F"
    "\x98\xE6\x9A\x96\xE3\x80\x82\xE5\x85\xAC\xE5\x9B\xAD\xE9\x87\x8C\xE7\x9A\x84\xE8\x8A\xB1\xE9\x83\xBD\xE5\xBC\x80\xE4"
    "\xBA\x86\xEF\xBC\x8C\xE5\xBE\x88\xE5\xA4\x9A\xE4\xBA\xBA\xE5\x91\xA8\xE6\x9C\xAB\xE5\xB8\xA6\xE7\x9D\x80\xE5\xAD\xA9"
    "\xE5\xAD\x90\xE5\x8E\xBB\xE6\x95\xA3\xE6\xAD\xA5\xE3\x80\x82",

    "A train leaves at 9:15 and travels 180 km at 72 km/h. The time taken is 180 / 72 = 2.5 hours, so it arrives at 11:45. "
    "If it waits 20 minutes along the way, it arrives at 12:05 instead.",

    "User: My kitchen tap drips all night. Can I fix it myself?\nAssistant: Usually, yes. Turn off the water under the sink, "
    "take the handle off, and replace the rubber washer. If it still drips, the valve seat is probably worn.",

    "SELECT c.name, COUNT(o.id) AS orders FROM customers c LEFT JOIN orders o ON o.customer_id = c.id WHERE c.created_at >= "
    "'2024-01-01' GROUP BY c.name HAVING COUNT(o.id) > 3 ORDER BY orders DESC LIMIT 10;",

    // Longer than the 128-token attention window.
    "Bread needs very little: flour, water, salt and yeast. Mix them until no dry flour is left, then let the bowl rest for "
    "half an hour before you touch it again. The rest does most of the work that kneading would do. After that, fold the "
    "dough over itself a few times, cover it, and leave it somewhere warm until it has roughly doubled. This can take one "
    "hour in summer and three in winter, so watch the dough and not the clock. Shape it gently, because the bubbles inside "
    "are what make the loaf light. Let it rise once more while the oven heats up. Bake it hot, with a tray of water on the "
    "lower shelf, because steam keeps the crust soft long enough for the loaf to grow. When it sounds hollow underneath, it "
    "is done. Leave it to cool for an hour before cutting, even though nobody ever does.",
};
