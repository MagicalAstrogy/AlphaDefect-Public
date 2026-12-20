using System.Reflection;
using MegaCrit.Sts2.Core.Events;
using shadowversebydmod.Scripts.Relics;

namespace Sts2Headless;

public sealed partial class Observation
{
    // In 1.7.0 all four buttons have the same TextKey. The display strings
    // are localized. Use the already configured relic of this ONE button,
    // which supplies the public Craft and ArchetypeA/B/C labels. Do not
    // invoke the callback, draw new offers or inspect hidden rewards.
    const string Offer37 = "SHADOWVERSEBYDMOD_EVENT_LEGACY_CROSSOVER.pages.CHOOSE.options.CRAFT";
    const string OlderOffer37 = "SHADOWVERSEBYDMOD-LEGACY_CROSSOVER.pages.CHOOSE.options.CRAFT";

    static LegacyAlterplaneArbiter Displayed37(EventOption option)
    {
        if (option.Relic is LegacyAlterplaneArbiter configured) return configured;
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        var captured = (typeof(EventOption).GetProperty("OnChosen", flags)?.GetValue(option) as Delegate)?.Target;
        var field = captured?.GetType().GetFields(flags)
            .SingleOrDefault(f => f.FieldType == typeof(LegacyAlterplaneArbiter));
        return field?.GetValue(captured) as LegacyAlterplaneArbiter
            ?? throw new InvalidDataException("LegacyCrossover display binding changed");
    }

    static int VisibleId37(string key)
    {
        int index = Vocab.IdQuiet(key);
        if (index <= Vocab.Unknown) throw new InvalidDataException("Missing public vocabulary entry " + key);
        return index;
    }

    void CrossoverOffer37(EventOption option, int parent)
    {
        if (option.TextKey is not (Offer37 or OlderOffer37) || option.IsLocked) return;
        var shown = option.Description.Variables;
        if (!shown.ContainsKey("Craft") || !shown.ContainsKey("ArchetypeA") ||
            !shown.ContainsKey("ArchetypeB") || !shown.ContainsKey("ArchetypeC"))
            throw new InvalidDataException("Incomplete Crossover description");
        Crossover37(Displayed37(option), parent, Zone.Offer);
    }

    // Same public tags before and after taking the offer. The option is
    // the parent during selection, so the existing greedy/PPO class key
    // sees these children. Held packages are run-wide like the native tags.
    // Do not mutate SelectedArchetypeIds, the four-family pool or its hash.
    void Crossover37(LegacyAlterplaneArbiter arbiter, int parent, Zone zone)
    {
        string pool = arbiter.CraftPoolId;
        string[] ids = [arbiter.ArchetypeA, arbiter.ArchetypeB, arbiter.ArchetypeC];
        if (string.IsNullOrEmpty(pool) && zone == Zone.Ally) return; // unconfigured relic
        if (ids.Any(string.IsNullOrEmpty) || ids.Distinct(StringComparer.Ordinal).Count() != 3)
            throw new InvalidDataException("Invalid Crossover package");
        // A legacy Abysscraft save can use one combined id. The 1.7.0
        // native reward pool expands it to two real archetypes.
        if (zone == Zone.Ally && pool == "ABYSSCRAFT_CARD_POOL" && ids.Contains("machina_natura"))
            ids = ids.Where(id => id != "machina_natura").Concat(["machina", "natura"])
                .Distinct(StringComparer.Ordinal).ToArray();
        Array.Sort(ids, StringComparer.Ordinal);
        int source = Vocab.Id(arbiter);
        Begin(); _f[0] = 1;
        Emit(null, TokenKind.Power, VisibleId37("CARD_POOL." + pool), zone, parent, source);
        foreach (var id in ids)
        {
            Begin(); _f[0] = 1;
            // The two new primary IDs both have zero vectors in the old EMA.
            // Keep their actual craft-specific IDs and add the first existing
            // same-name vocabulary entry as an auxiliary concept only.
            int concept = pool == "ABYSSCRAFT_CARD_POOL" && id is ("machina" or "natura")
                ? VisibleId37(ShadowverseBridge.ArchetypeKey("FORESTCRAFT_CARD_POOL", id))
                : 0;
            Emit(null, TokenKind.Power, VisibleId37(ShadowverseBridge.ArchetypeKey(pool, id)), zone, parent, concept);
        }
    }
}
