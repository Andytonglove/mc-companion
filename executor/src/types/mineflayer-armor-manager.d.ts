/**
 * Ambient declaration for mineflayer-armor-manager 2.0.1, which ships no
 * TypeScript definitions. The package exports a single plugin function.
 *
 * The plugin is loaded for its explicit API only; plugins.ts removes the
 * autonomous `playerCollect` listeners it installs so the single-body
 * ownership rules are not bypassed.
 */
declare module 'mineflayer-armor-manager' {
  import type { Bot } from 'mineflayer';

  interface ArmorManager {
    equipAllArmor(): Promise<void>;
    unequipAllArmor(): Promise<void>;
  }

  function armorManager(bot: Bot): void;

  namespace armorManager {
    // eslint-disable-next-line @typescript-eslint/no-empty-interface
    interface ArmorManagerApi extends ArmorManager {}
  }

  export = armorManager;
}
