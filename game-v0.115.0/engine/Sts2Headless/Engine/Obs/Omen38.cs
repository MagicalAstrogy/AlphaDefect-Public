using System.Reflection;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using shadowversebydmod.Scripts.Beelzebub;

namespace Sts2Headless;

public sealed partial class Observation
{
    // 1.7.0 exposes the remaining count in DisplayAmount. The kind of
    // interruption and the alternative costs are in the tooltip instead.
    // Read only the fields used to render the current public description.
    // No move generation, RNG, seed, roadmap, card or event queries.
    static class Omen38
    {
        const BindingFlags Flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        static readonly PropertyInfo State = typeof(BeelzebubMechanicPower).GetProperty("State", Flags)
            ?? throw new MissingMemberException("BeelzebubMechanicPower.State");

        static readonly IReadOnlyDictionary<string, PropertyInfo> Fields = new[] {
            "Broken", "Goal", "Progress", "IsField", "Move", "Need",
            "Block", "GuardGoal", "SuperEvolutions", "EffectiveParty", "CardsPlayed", "CardGoal",
            "FinalStand", "Tower", "VesselCapPercent", "PendingVesselBlock"
        }.ToDictionary(k => k, k => State.PropertyType.GetProperty(k, Flags)
            ?? throw new MissingMemberException("BeelzebubBattle." + k));

        internal static object? Of(BeelzebubMechanicPower p) => State.GetValue(p);
        internal static T Read<T>(object s, string field) =>
            Fields[field].GetValue(s) is T value ? value : throw new InvalidDataException(field);
        internal static string Name(object s, string field) => Read<Enum>(s, field).ToString();

        internal static bool Is(AttackIntent attack, string type) =>
            attack.GetType().Assembly == typeof(BeelzebubHl).Assembly &&
            attack.GetType().FullName == "shadowversebydmod.Scripts.Beelzebub." + type;

        // Mirror the actual need.* localization key. Both Field moves
        // use HpLoss internally but their visible progress differs.
        internal static int Category(object s)
        {
            if (Name(s, "Move") == "Field") return 10;
            if (Read<bool>(s, "IsField")) return 9;
            return Name(s, "Need") switch
            {
                "Hits" => 0, "HpLoss" => 1, "Energy" => 2,
                "DebuffsOrBlock" => 3, "Debuffs" => 4, "Attacks" => 5,
                "Skills" => 6, "Exhausts" => 7, "EvolutionOrCards" => 8,
                _ => throw new InvalidDataException("Unknown active interruption requirement")
            };
        }
    }

    void OmenPanel38(BeelzebubOmenPower p, int piercing)
    {
        if (Omen38.Of(p) is not { } s) return;
        _y[7] = piercing;
        if (Omen38.Read<bool>(s, "Broken"))
        {
            _y[0] = 1;
            return; // The interrupted tooltip no longer shows the task.
        }
        int goal = Omen38.Read<int>(s, "Goal");
        if (goal <= 0) return;
        int k = Omen38.Category(s);
        // Keep all existing display and ordering features. Power fields
        // 17..19 are gates elsewhere in the policy and must stay clear.
        if (k < 9) _f[8+k] = 1;
        else _x[k-9] = 1;
        _y[1] = Omen38.Read<int>(s, "Progress");
        _y[2] = goal;
        if (k == 3)
        {
            _y[3] = Omen38.Read<int>(s, "Block");
            _y[4] = Omen38.Read<int>(s, "GuardGoal");
        }
        else if (k == 8)
        {
            _y[3] = Omen38.Read<int>(s, "SuperEvolutions");
            _y[4] = Omen38.Read<int>(s, "EffectiveParty");
            _y[5] = Omen38.Read<int>(s, "CardsPlayed");
            _y[6] = Omen38.Read<int>(s, "CardGoal");
        }
    }

    void VesselPanel38(BeelzebubAstralVesselPower p)
    {
        if (Omen38.Of(p) is not { } s) return;
        if (Omen38.Read<bool>(s, "FinalStand"))
        {
            _y[0] = 1;
            return; // The lifted form shows neither a cap nor pending block.
        }
        _y[1] = Omen38.Read<bool>(s, "Tower") ? 1 : 0;
        _y[2] = Omen38.Read<int>(s, "VesselCapPercent");
        _y[3] = Omen38.Read<int>(s, "PendingVesselBlock");
    }

    // This custom 1.7.0 intent initializes MultiAttackIntent with zero
    // base damage. Its public label and override compute damage *after*
    // the dispel. Use that total for the corresponding per-hit preview.
    static bool Dispel38(AttackIntent atk, Creature owner) =>
        V30 && KingRoute.Active && owner.Monster is BeelzebubHl boss &&
        Omen38.Is(atk, "BeelzebubDispelIntent") &&
        boss.NextMove.Intents.Any(item => ReferenceEquals(item, atk));
}
